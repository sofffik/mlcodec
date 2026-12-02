#!/usr/bin/env bash
# xet_measure.sh - measure, OFFLINE, how many bytes Hugging Face Xet storage would
# store for the files under a directory, using the real xet-core code.
#
# How: builds the upstream `xtool` binary (crate hf-xet, feature internal-tools) at a
# pinned commit and runs `xtool --endpoint local://<dir> file upload --output <json> FILES`.
# That is the real upload session (chunker, in-session dedup, xorb forming, per-chunk
# compression choice, shard building) writing into a local directory CAS (LocalClient).
# No token, no Hub, no network during the measurement.
#
# Usage:   xet_measure.sh <directory>
# Output:  exactly one line on stdout:
#   XET raw_bytes=<n> xorb_bytes=<n> shard_bytes=<n> chunks=<n> unique_chunks=<n> seconds=<n>
# Everything else (build log, details, warnings) goes to stderr.
#
# Environment knobs (all optional):
#   XET_WORK       work directory (clone, build, local CAS). Default: $RUNNER_TEMP/xet_measure or /tmp/xet_measure
#   XET_GLOB       file name pattern, e.g. '*.gguf'. Default: '*' (paths under .git/ and .cache/ are skipped)
#   XET_WORKERS    files ingested concurrently. Default 1 (deterministic, best dedup). The client default is 8.
#   XET_REAP       auto|1|0. Delete each xorb file right after it is written and counted, so the CAS
#                  does not need as much disk as the input. auto = only when free disk is short.
#   XET_NO_SHA256  1 = pass --no-sha256 (faster; shard loses the per-file sha256 entry)
#   XET_KEEP       1 = keep the local CAS directory after the run
#   XET_COMMIT / XET_REPO / XET_TOOLCHAIN   pinned source and Rust toolchain
set -euo pipefail

XET_COMMIT="${XET_COMMIT:-eb7e66f223010ece90f08cb736295f67b5788dbb}"
XET_REPO="${XET_REPO:-https://github.com/huggingface/xet-core.git}"
XET_TOOLCHAIN="${XET_TOOLCHAIN:-1.95.0}"
XET_WORKERS="${XET_WORKERS:-1}"
XET_GLOB="${XET_GLOB:-*}"
XET_REAP="${XET_REAP:-auto}"
XET_NO_SHA256="${XET_NO_SHA256:-0}"
XET_KEEP="${XET_KEEP:-0}"

log() { printf '%s\n' "$*" >&2; }
die() { log "ERROR: $*"; exit 1; }

# Sum a stream of integers (one per line) with 64-bit shell arithmetic.
sum_stream() {
  local t=0 x
  while IFS= read -r x; do
    if [ -n "$x" ]; then t=$((t + x)); fi
  done
  printf '%s\n' "$t"
}

[ $# -ge 1 ] || die "usage: $0 <directory>"
[ -d "$1" ] || die "not a directory: $1"
INPUT_DIR="$(cd "$1" && pwd)"

WORK="${XET_WORK:-${RUNNER_TEMP:-/tmp}/xet_measure}"
mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd)"
case "$WORK" in
  *[[:space:]]*) die "work directory must not contain whitespace: $WORK" ;;
esac
SRC="$WORK/xet-core"
CAS="$WORK/cas"
OUT_JSON="$WORK/upload_results.json"
STATS_TXT="$WORK/chunk_stats.txt"
REAP_LOG="$WORK/reaped_sizes.txt"

# ---------------------------------------------------------------- input files
FILES=()
while IFS= read -r -d '' f; do
  FILES+=("$f")
done < <(find -L "$INPUT_DIR" -type f -name "$XET_GLOB" \
           -not -path '*/.git/*' -not -path '*/.cache/*' -print0 | sort -z)
[ "${#FILES[@]}" -gt 0 ] || die "no files matching '$XET_GLOB' under $INPUT_DIR"

RAW_BYTES=0
for f in "${FILES[@]}"; do
  s="$(stat -L -c %s -- "$f")"
  RAW_BYTES=$((RAW_BYTES + s))
done
log "input: ${#FILES[@]} files, $RAW_BYTES bytes, from $INPUT_DIR"

# ---------------------------------------------------------------- toolchain
if ! command -v cargo >/dev/null 2>&1 && [ -f "$HOME/.cargo/env" ]; then
  # shellcheck disable=SC1091
  . "$HOME/.cargo/env"
fi
if ! command -v cargo >/dev/null 2>&1; then
  log "cargo not found: installing rustup"
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain none >&2
  # shellcheck disable=SC1091
  . "$HOME/.cargo/env"
fi
if command -v rustup >/dev/null 2>&1; then
  rustup toolchain install "$XET_TOOLCHAIN" --profile minimal --no-self-update >&2
  CARGO=(cargo "+$XET_TOOLCHAIN")
else
  log "WARNING: rustup not found; using the system cargo ($(cargo --version)). xet-core CI uses $XET_TOOLCHAIN."
  CARGO=(cargo)
fi
if ! command -v cc >/dev/null 2>&1 || ! command -v cmake >/dev/null 2>&1; then
  log "C compiler or cmake missing: trying apt-get (best effort)"
  if command -v sudo >/dev/null 2>&1; then
    sudo apt-get update -y >&2 || true
    sudo apt-get install -y build-essential cmake pkg-config >&2 || true
  fi
fi
command -v git >/dev/null 2>&1 || die "git is required"

# ---------------------------------------------------------------- source at pinned commit
if [ ! -d "$SRC/.git" ]; then
  git init -q "$SRC"
  git -C "$SRC" remote add origin "$XET_REPO"
fi
if [ "$(git -C "$SRC" rev-parse HEAD 2>/dev/null || true)" != "$XET_COMMIT" ]; then
  git -C "$SRC" fetch -q --depth 1 origin "$XET_COMMIT"
  git -C "$SRC" checkout -q --detach FETCH_HEAD
fi
[ "$(git -C "$SRC" rev-parse HEAD)" = "$XET_COMMIT" ] || die "checkout is not at $XET_COMMIT"

# ---------------------------------------------------------------- build xtool (release)
# The workspace release profile uses fat LTO and debug info; that only slows the build
# and does not change what is computed, so relax it unless the caller set these already.
export CARGO_PROFILE_RELEASE_LTO="${CARGO_PROFILE_RELEASE_LTO:-thin}"
export CARGO_PROFILE_RELEASE_DEBUG="${CARGO_PROFILE_RELEASE_DEBUG:-0}"

# $1 = feature list, $2 = extra cargo flag ("--locked" or empty)
build_xtool() {
  ( cd "$SRC" && "${CARGO[@]}" build --release $2 -p hf-xet --bin xtool --features "$1" ) >&2
}
if ! build_xtool "internal-tools" "--locked"; then
  log "locked build failed; retrying without --locked (Cargo.lock may lag the manifests)"
  if ! build_xtool "internal-tools" ""; then
    log "build with 'internal-tools' failed; retrying with the feature set upstream CI tests (adds 'simulation')"
    build_xtool "internal-tools,simulation" ""
  fi
fi
XTOOL="${CARGO_TARGET_DIR:-$SRC/target}/release/xtool"
[ -x "$XTOOL" ] || die "xtool binary not found at $XTOOL"

# ---------------------------------------------------------------- local CAS layout
# local://<CAS>  ->  LocalClient rooted at <CAS>/xet/xorbs
#   xorbs  : <CAS>/xet/xorbs/xorbs/default.<64 hex>      (+ .tagset sidecars, not counted)
#   shards : <CAS>/xet/xorbs/shards/<64 hex>.mdb
#   index  : <CAS>/xet/xorbs/global_dedup_lookup.redb    (not counted)
rm -rf "$CAS"
mkdir -p "$CAS"
XORB_DIR="$CAS/xet/xorbs/xorbs"
SHARD_DIR="$CAS/xet/xorbs/shards"
: > "$REAP_LOG"
rm -f "$OUT_JSON" "$STATS_TXT"

xorb_files() {
  find "$XORB_DIR" -maxdepth 1 -type f -regextype posix-extended \
       -regex '.*/default\.[0-9a-f]{64}' "$@" 2>/dev/null || true
}
shard_files() {
  find "$SHARD_DIR" -maxdepth 1 -type f -name '*.mdb' "$@" 2>/dev/null || true
}

# Count a finished xorb file, then delete it. Finished xorbs appear by atomic rename
# (temp files are named .default.<hash>.<random>.tmp and never match the pattern).
reap_once() {
  local f s
  while IFS= read -r -d '' f; do
    s="$(stat -c %s -- "$f" 2>/dev/null)" || continue
    if rm -f -- "$f" 2>/dev/null; then
      printf '%s\n' "$s" >> "$REAP_LOG"
    fi
  done < <(xorb_files -print0)
}

REAP=0
case "$XET_REAP" in
  1) REAP=1 ;;
  0) REAP=0 ;;
  auto)
    AVAIL="$(df -PB1 "$WORK" | awk 'NR==2{print $4}')"
    NEED=$((RAW_BYTES + RAW_BYTES / 50 + 1073741824))
    if [ "$AVAIL" -lt "$NEED" ]; then
      REAP=1
      log "free disk $AVAIL < needed $NEED bytes: xorb files will be counted and deleted as they are written"
    fi
    ;;
  *) die "XET_REAP must be auto, 1 or 0" ;;
esac

# ---------------------------------------------------------------- run (offline, no token)
unset HF_TOKEN HF_ENDPOINT || true
export DO_NOT_TRACK=1
export HF_XET_CACHE="$WORK/xet_cache"
export HF_XET_DATA_MAX_CONCURRENT_FILE_INGESTION="$XET_WORKERS"

ARGS=(--endpoint "local://$CAS" file upload --output "$OUT_JSON")
if [ "$XET_NO_SHA256" = "1" ]; then
  ARGS+=(--no-sha256)
fi

log "running: $XTOOL ${ARGS[*]} <${#FILES[@]} files>  (workers=$XET_WORKERS reap=$REAP)"
T0="$(date +%s)"
"$XTOOL" "${ARGS[@]}" "${FILES[@]}" >&2 &
XPID=$!
REAPER=""
if [ "$REAP" = "1" ]; then
  ( while kill -0 "$XPID" 2>/dev/null; do reap_once; sleep 2; done ) &
  REAPER=$!
fi
RC=0
wait "$XPID" || RC=$?
T1="$(date +%s)"
if [ -n "$REAPER" ]; then
  wait "$REAPER" || true
fi
[ "$RC" -eq 0 ] || die "xtool exited with status $RC"
SECS=$((T1 - T0))

# ---------------------------------------------------------------- bytes on disk
REAPED_BYTES="$(sum_stream < "$REAP_LOG")"
REAPED_COUNT="$(wc -l < "$REAP_LOG" | tr -d '[:space:]')"
REMAIN_BYTES="$(xorb_files -printf '%s\n' | sum_stream)"
REMAIN_COUNT="$(xorb_files -printf '.\n' | wc -l | tr -d '[:space:]')"
XORB_BYTES=$((REAPED_BYTES + REMAIN_BYTES))
XORB_COUNT=$((REAPED_COUNT + REMAIN_COUNT))
SHARD_BYTES="$(shard_files -printf '%s\n' | sum_stream)"
SHARD_COUNT="$(shard_files -printf '.\n' | wc -l | tr -d '[:space:]')"

# ---------------------------------------------------------------- chunk counts from xtool's JSON
# xtool writes Vec<XetFileMetadata>; each entry carries dedup_metrics (DeduplicationMetrics).
CHUNKS=-1; UNIQUE=-1; NEW_BYTES=-1; DEDUP_BYTES=-1; DEFRAG_BYTES=-1; TOTAL_BYTES=-1; NFILES=-1
if command -v python3 >/dev/null 2>&1 && [ -s "$OUT_JSON" ]; then
  if python3 - "$OUT_JSON" <<'PY' | tr -d '\r' > "$STATS_TXT"
import json
import sys

rows = json.load(open(sys.argv[1]))


def total(key):
    return sum(int((row.get("dedup_metrics") or {}).get(key, 0)) for row in rows)


print(
    total("total_chunks"),
    total("new_chunks"),
    total("new_bytes"),
    total("deduped_bytes"),
    total("defrag_prevented_dedup_bytes"),
    total("total_bytes"),
    len(rows),
)
PY
  then
    read -r CHUNKS UNIQUE NEW_BYTES DEDUP_BYTES DEFRAG_BYTES TOTAL_BYTES NFILES < "$STATS_TXT"
  else
    log "WARNING: could not parse $OUT_JSON; chunk counts are reported as -1"
  fi
else
  log "WARNING: python3 or $OUT_JSON missing; chunk counts are reported as -1"
fi

# ---------------------------------------------------------------- sanity checks (stderr only)
if [ "$TOTAL_BYTES" != "-1" ] && [ "$TOTAL_BYTES" != "$RAW_BYTES" ]; then
  log "WARNING: xtool processed $TOTAL_BYTES bytes but the input files hold $RAW_BYTES bytes"
fi
if [ "$NFILES" != "-1" ] && [ "$NFILES" != "${#FILES[@]}" ]; then
  log "WARNING: xtool reported $NFILES files, expected ${#FILES[@]}"
fi
if [ "$CHUNKS" = "0" ] && [ "$RAW_BYTES" -gt 0 ]; then
  log "WARNING: dedup_metrics missing from the JSON; chunk counts are reported as -1"
  CHUNKS=-1; UNIQUE=-1
fi
if [ "$XORB_COUNT" -eq 0 ] && [ "$RAW_BYTES" -gt 0 ]; then
  log "WARNING: no xorb files found under $XORB_DIR - the on-disk layout may have changed"
fi
if [ "$SHARD_COUNT" -eq 0 ]; then
  log "WARNING: no shard files found under $SHARD_DIR - the on-disk layout may have changed"
fi

log "XET_DETAIL commit=$XET_COMMIT files=${#FILES[@]} workers=$XET_WORKERS reap=$REAP xorbs=$XORB_COUNT shards=$SHARD_COUNT new_bytes=$NEW_BYTES deduped_bytes=$DEDUP_BYTES defrag_prevented_dedup_bytes=$DEFRAG_BYTES stored_total=$((XORB_BYTES + SHARD_BYTES))"

if [ "$XET_KEEP" != "1" ]; then
  chmod -R u+w "$CAS" 2>/dev/null || true
  rm -rf "$CAS"
fi

printf 'XET raw_bytes=%s xorb_bytes=%s shard_bytes=%s chunks=%s unique_chunks=%s seconds=%s\n' \
  "$RAW_BYTES" "$XORB_BYTES" "$SHARD_BYTES" "$CHUNKS" "$UNIQUE" "$SECS"
