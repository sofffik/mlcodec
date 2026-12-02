# Measuring real Xet storage bytes offline (xet-core)

Source read: `github.com/huggingface/xet-core`, branch `main`, commit
**`eb7e66f223010ece90f08cb736295f67b5788dbb`** (2026-12-02, workspace version 1.8.1).
All links below are permalinks to that commit: `https://github.com/huggingface/xet-core/blob/eb7e66f223010ece90f08cb736295f67b5788dbb/<path>`.

Status of this document: every statement under "verified in source" was read in the
files named. **Nothing was compiled or run against real xet-core.** Only the shell
plumbing of the script was run, against a stub `cargo` and a stub `xtool`.

## Short answer

**Case 1 applies.** The repository already ships a binary that uploads local files into a
local directory CAS with no network and no token: `xtool`, in crate `hf-xet` (directory
`xet_pkg`), behind the feature `internal-tools`. No Rust has to be written.

```
cargo +1.95.0 build --release -p hf-xet --bin xtool --features internal-tools
target/release/xtool --endpoint local:///abs/cas file upload --output out.json FILE1 FILE2 ...
```

- xorbs land in `/abs/cas/xet/xorbs/xorbs/default.<64 hex xorb hash>`
- shards land in `/abs/cas/xet/xorbs/shards/<64 hex shard hash>.mdb`
- `out.json` holds per-file chunk and dedup counts

One command for the number: `bash xet_measure.sh /path/to/dir`

## 1. Existing binary for an offline local-directory upload

### 1a. The binary and its command line (verified in source)

`xet_pkg/Cargo.toml` L28-L31:

```toml
[[bin]]
name = "xtool"
path = "src/bin/xtool/main.rs"
required-features = ["internal-tools"]
```

`xet_pkg/src/bin/xtool/main.rs` L26-L30 (the `--endpoint` flag) and L83-L93 (the subcommand):

```rust
    /// CAS endpoint URL or local path (direct mode), or Hub endpoint (Hub mode).
    ///
    /// In direct mode (no --repo-type/--repo-id): this is the CAS endpoint.
    /// Accepts https:// URLs, absolute paths (auto-prefixed with local://),
    /// or explicit local:// URLs.
```

```rust
    /// Upload one or more files (or stdin) to a local CAS endpoint.
    /// ...
    /// Uploads to remote endpoints are disallowed: files uploaded outside of
    /// the hub APIs are not registered with a repo and would be garbage
    /// collected. Use a local endpoint (e.g. `--endpoint /path/to/dir`).
    Upload(UploadArgs),
```

`xet_pkg/src/bin/xtool/upload.rs` L15-L31 gives the flags of `file upload`: positional
`files`, `--no-sha256`, `--dump-stats`, `--output <path>` ("Write JSON results to this file
instead of stdout"). Upstream's own CLI test calls it exactly this way
(`xet_pkg/tests/test_xtool_cli.rs` L12-L19 and L318-L328):

```rust
    let endpoint = format!("local://{}", cas_dir.display());
    Command::new(xtool_bin()).arg("--endpoint").arg(&endpoint).args(args)
    // ...
    &["file", "upload", "--output", json_path.to_str().unwrap(), src.to_str().unwrap()]
```

### 1b. Proof that `local://` means a directory on disk, with no network

`xet_data/src/processing/remote_client_interface.rs` L16-L21:

```rust
    if let Some(local_path) = session.local_path(&config.ctx) {
        #[cfg(not(target_family = "wasm"))]
        {
            let xorb_path = local_path.join("xet").join("xorbs");
            Ok(xet_client::cas_client::LocalClient::new(runtime, xorb_path).await?)
        }
```

`LocalClient` is compiled without the `simulation` feature (`xet_client/src/cas_client/simulation/mod.rs`
L29-L37: only `#[cfg(not(target_family = "wasm"))]`).

### 1c. Where xorbs and shards land (verified in source)

`xet_client/src/cas_client/simulation/local_client.rs` L308-L318 and L362-L364:

```rust
        let shard_dir = base_dir.join("shards");
        ...
        let xorb_dir = base_dir.join("xorbs");
        ...
        let db_path = base_dir.join("global_dedup_lookup.redb");
```

```rust
    fn get_path_for_entry(&self, hash: &MerkleHash) -> PathBuf {
        self.xorb_dir.join(format!("default.{hash:?}"))
    }
```

`base_dir` is `<cas>/xet/xorbs` (1b), so:

| what | path | counted by the script |
|---|---|---|
| xorb objects | `<cas>/xet/xorbs/xorbs/default.<hash>` | yes, `xorb_bytes` |
| xorb tag sidecars (emulated S3 tags) | `<cas>/xet/xorbs/xorbs/default.<hash>.tagset` | no |
| shards | `<cas>/xet/xorbs/shards/<hash>.mdb` (`shard_file_name`, `metadata_shard/utils.rs` L35-L37) | yes, `shard_bytes` |
| lookup database of the emulated server | `<cas>/xet/xorbs/global_dedup_lookup.redb` | no |
| client session and cache shards | `<cas>/xet/shard-session`, `<cas>/xet/shard-cache` (`configurations.rs` L112-L116) | no |

What is written into an xorb file (`local_client.rs` L1789-L1829): the serialized xorb as the
client sends it, plus a footer that the local client rebuilds
(`reconstruct_xorb_with_footer`). The serialized xorb is produced by the real upload path,
`xet_data/src/processing/file_upload_session.rs` L485-L498:

```rust
        // Serialize the object; this can be relatively expensive, so run it on a compute thread.
        // XORBs are sent without footer - the server/client reconstructs it from chunk data.
        ...
                SerializedXorbObject::from_xorb(
                    xorb,
                    false,
                    compression_policy.as_str(),
                    compression_scheme_retest_interval,
                )
```

Shards are stored re-serialized, per the source comment "Store the shard exactly as CAS
does" (`local_client.rs` L1683-L1709).

### 1d. Where the chunk counts come from (verified in source)

`file upload --output` writes `Vec<XetFileMetadata>` as JSON (`upload.rs` L38-L40).
`xet_pkg/src/xet_session/upload_commit.rs` L113-L126:

```rust
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct XetFileMetadata {
    #[serde(skip)]
    pub task_id: UniqueId,
    pub xet_info: XetFileInfo,
    /// Per-file deduplication and chunking metrics.
    pub dedup_metrics: DeduplicationMetrics,
    pub tracking_name: Option<String>,
}
```

`xet_data/src/deduplication/dedup_metrics.rs` L3-L21: `DeduplicationMetrics` derives
`Serialize` and has `total_bytes, deduped_bytes, new_bytes, deduped_bytes_by_global_dedup,
defrag_prevented_dedup_bytes, total_chunks, deduped_chunks, new_chunks, ...,
xorb_bytes_uploaded, shard_bytes_uploaded, total_bytes_uploaded`.
The script reports `chunks = sum(total_chunks)` and `unique_chunks = sum(new_chunks)`.
`new_chunks` is the number of chunks actually put into xorbs
(`file_deduplication.rs` L245-L248); see caveat 4d for why it can exceed the number of
distinct chunk hashes.

### 1e. Other existing tools (verified in source, not used by the script)

- `xtool --endpoint local:///abs/cas dedup --migrate --sequential FILES` does a real upload
  into the local CAS through the lower-level `FileUploadSession` and prints
  `Transmitted <n> bytes in total.` (xorb bytes plus shard bytes; `dedup.rs` L90, L136-L137).
  It prints no chunk counts.
- `xtool dedup` without `--migrate` is a "dry run", but against a `local://` endpoint it still
  writes xorbs: the dry-run flag only reaches `RemoteClient` (`remote_client_interface.rs`
  L16-L37).
- `x clean <file>` (crate `xet-data`, feature `internal-tools`, `xet_data/src/processing/bin/example.rs`
  L88-L89) cleans one file into `$PWD/xet/...` via `TranslatorConfig::local_config`.
- `cargo run -p xet-data --example chunk -- -i FILE` prints `<chunk hash> <size>` per chunk
  (`xet_data/examples/chunk/main.rs`), useful for counting distinct chunk hashes.

## 2. Smallest Rust program

Not needed (case 1). For reference only, the same thing in-process is about 25 lines, built
from the calls `xtool` itself makes. **Not compiled; not used by the script.** Signatures
read at the pinned commit:

- `XetConfig::new() -> XetConfig` (`xet_runtime/src/config/xet_config.rs` L147)
- `XetRuntime::new(config: &XetConfig) -> Result<Arc<XetRuntime>, RuntimeError>` (`core/runtime/native.rs` L167)
- `XetContext::new(config: XetConfig, runtime: Arc<XetRuntime>) -> XetContext` (`core/context.rs` L34)
- `XetRuntime::external_run_async_task<F>(&self, future: F) -> Result<F::Output, RuntimeError>` (L390)
- `TranslatorConfig::local_config(ctx: &XetContext, base_dir: impl AsRef<Path>) -> Result<TranslatorConfig>` (`configurations.rs` L151)
- `FileUploadSession::new(config: Arc<TranslatorConfig>) -> Result<Arc<FileUploadSession>>` (async, `file_upload_session.rs` L102)
- `clean_file(processor: Arc<FileUploadSession>, filename: impl AsRef<Path>, sha256_policy: Sha256Policy) -> Result<(XetFileInfo, DeduplicationMetrics)>` (async, `data_client.rs` L63-L67)
- `FileUploadSession::finalize(self: Arc<Self>) -> Result<DeduplicationMetrics>` (async, L866)
- lower level, if ever wanted: `SerializedXorbObject::from_xorb(xorb: RawXorbData, serialize_footer: bool, compression_policy: &str, compression_scheme_retest_interval: usize) -> Result<Self, CoreError>` (`xorb_object_format.rs` L1380-L1385), `Chunker::new(target: usize)`, `chunker.next_block(&[u8], bool)`, `chunker.finish() -> Option<Chunk>` (as used in `xet_data/examples/chunk/main.rs` L41-L58)

```rust
// xet_pkg/src/bin/xet_measure.rs  (would be auto-discovered as a bin of crate hf-xet)
use std::sync::Arc;

use anyhow::Result;
use xet_data::processing::configurations::TranslatorConfig;
use xet_data::processing::data_client::clean_file;
use xet_data::processing::{FileUploadSession, Sha256Policy};
use xet_runtime::core::{XetContext, XetRuntime};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let cas_dir = args.next().expect("usage: xet_measure <abs cas dir> <file>...");
    let files: Vec<String> = args.collect();

    let config = xet_runtime::config::XetConfig::new();
    let runtime = XetRuntime::new(&config).map_err(|e| anyhow::anyhow!(e))?;
    let ctx = XetContext::new(config, runtime.clone());

    runtime.external_run_async_task(async move {
        let session = FileUploadSession::new(Arc::new(TranslatorConfig::local_config(&ctx, &cas_dir)?)).await?;
        for f in files {
            clean_file(session.clone(), f, Sha256Policy::Compute).await?;
        }
        let m = session.finalize().await?;
        println!(
            "raw_bytes={} xorb_bytes={} shard_bytes={} chunks={} unique_chunks={}",
            m.total_bytes, m.xorb_bytes_uploaded, m.shard_bytes_uploaded, m.total_chunks, m.new_chunks
        );
        anyhow::Ok(())
    })?
}
```

Its one advantage over `xtool`: session-level `xorb_bytes_uploaded` and
`shard_bytes_uploaded` straight from the code, with no directory listing.

## 3. Does the `hf_xet` PyPI wheel expose an offline path?

**Yes, by source; not executed here** (no wheel was installed).

- Newest wheel on PyPI on 2026-12-02: `hf-xet 1.8.0` (uploaded 2026-10-30), tag `v1.8.0` =
  commit `e551f0a75f989b8ee1a474c5f83c80ad4903f84d`. It is not the pinned `main` commit.
- The wheel's own tests upload to a local directory, in both `v1.8.0` and `main`
  (`hf_xet/tests/conftest.py` L13-L26):

```python
@pytest.fixture
def endpoint(tmp_path):
    """Local CAS endpoint backed by a per-test temp directory."""
    return f"local://{tmp_path / 'cas'}"

    commit = hf_xet.XetSession().new_upload_commit(endpoint=endpoint)
    h = commit.start_upload_bytes(data, sha256=hf_xet.SKIP_SHA256)
    commit.wait_to_finish()
```

- `hf_xet/src/lib.rs` L66, L86, L88 (also in `v1.8.0`) registers `PyXetSession`,
  `DeduplicationMetrics` and `XetCommitReport`; `wait_to_finish()` returns `XetCommitReport`
  (`py_upload_commit.rs` L313), whose `dedup_metrics` field is readable from Python
  (`pyclass(get_all)`, `upload_commit.rs` L77-L86).
- `hf_xet.hash_files(file_paths)` is purely local too (`legacy/functions.rs` L211-L227) but
  returns only the file hash and size, no stored-bytes figure.
- The legacy `hf_xet.upload_files(file_paths, endpoint, token_info, token_refresher,
  progress_updater, _repo_type, ...)` takes the same endpoint string (L137-L148); it is
  marked deprecated.

Best-guess snippet (attribute names from the Rust structs; needs one run to confirm):

```python
import hf_xet
commit = hf_xet.XetSession().new_upload_commit(endpoint="local:///abs/cas")
for p in files:
    commit.start_upload_file(p, sha256=hf_xet.COMPUTE_SHA256)
m = commit.wait_to_finish().dedup_metrics
print(m.total_bytes, m.xorb_bytes_uploaded, m.shard_bytes_uploaded, m.total_chunks, m.new_chunks)
```

This is a cheap cross-check of the Rust build (no compile), on the released version.

## 4. Why the offline number can differ from what the Hub stores

a. **Global dedup is absent.** Against the Hub the client asks the server whether chunks
   already exist in other repositories: the first chunk of each file and chunks whose hash
   is `0 mod 1024`, at most one query per 256 chunks (`file_deduplication.rs` L158-L172;
   `metadata_shard/constants.rs` L8 and L23-L25; `config/groups/data.rs` L14). The local CAS
   is empty at start, so nothing matches. The offline figure is therefore what this set
   costs by itself: an upper bound on what an upload of it adds. For files that already
   exist elsewhere on the Hub the true added bytes can be far lower.

b. **Local shard cache.** A real client also dedups against shards cached from earlier
   sessions (`shard_interface/native.rs` L173-L199). The script starts from an empty CAS
   directory, so this is absent too.

c. **Concurrency changes dedup.** The client ingests up to 8 files at once
   (`max_concurrent_file_ingestion`, `config/groups/data.rs` L30). A file can only dedup
   against chunks that are already registered in an xorb; chunks still buffered in another
   file being read at the same time are invisible. The script defaults to 1 file at a time
   (best dedup, repeatable). `XET_WORKERS=8` mimics the client default.

d. **Dedup is sometimes refused on purpose.** "Defrag prevention" declines to dedup short
   scattered runs (target at least 8 chunks per range on average over the last 128 ranges,
   hysteresis 0.5; `config/groups/deduplication.rs` L7-L25). Those chunks are stored again,
   so `unique_chunks` (chunks stored) can exceed the number of distinct chunk hashes. The
   script prints `defrag_prevented_dedup_bytes` on stderr.

e. **Chunk and xorb limits** (`xorb_object/constants.rs` L5-L22): target chunk 64 KiB,
   minimum 8 KiB, maximum 128 KiB; an xorb is cut at 64 MiB or 8192 chunks.

f. **Compression is per chunk, the scheme is picked from a sample.** With policy `auto`
   (default), inside an xorb each run of 32 chunks of one file gets one scheme, decided
   from the first chunk of the run only: byte-grouping-4 + LZ4 if the predictor recommends
   it, else LZ4 (`xorb_object_format.rs` L1432-L1450; `compression_scheme.rs` L126-L136;
   interval 32 in `config/groups/xorb.rs` L13). Any chunk that does not shrink is stored raw
   (`xorb_chunk_format.rs` L129-L130). Each chunk carries an 8-byte header (L16-L21).

g. **Footer.** The local xorb file includes a footer of about 40 bytes per chunk
   (32-byte chunk hash + two 4-byte offsets, `xorb_object_format.rs` L420-L428); the client
   transmits the xorb without it. What the production server keeps on disk is not in this
   repository. For 64 KiB chunks the footer is about 0.06 % of the xorb.

h. **Shards.** The local shard is the server-side form, but it keeps the per-file
   verification entries "where CAS trims it" (`local_client.rs` L1688-L1691), so local
   `shard_bytes` slightly overstates. The production server also keeps file metadata in its
   own database, which nothing here can measure.

i. **Version.** The script pins `main` (1.8.1 in development). Users upload with released
   wheels (1.8.0 today). Chunking and format constants were not compared between the two.

j. **Server-side life cycle** (garbage collection, re-packing) is outside this repository.

## 5. The script

`xet_measure.sh` (same content as the separate file next to this document).
Summary line on stdout, everything else on stderr:

```
XET raw_bytes=<n> xorb_bytes=<n> shard_bytes=<n> chunks=<n> unique_chunks=<n> seconds=<n>
```

- `raw_bytes`: sum of the input file sizes
- `xorb_bytes`: bytes of xorb objects in the local CAS, footer included, after dedup across the whole set
- `shard_bytes`: bytes of `.mdb` shards in the local CAS
- `chunks` / `unique_chunks`: `total_chunks` / `new_chunks` summed over files; `-1` if the JSON could not be read
- `seconds`: wall time of the `xtool` run only (build excluded)

Disk: the local CAS needs about as much disk as the stored xorbs (close to `raw_bytes` for
GGUF). With `XET_REAP=auto` (default) the script checks free space and, if short, counts and
deletes each xorb file right after it is written. The upload code never reads an xorb back
(`local_client.rs` `upload_xorb`, `upload_shard`), so this should be safe, but it has not
been run.

```bash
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
```

## 6. Verified versus best guess

Verified by reading source at the pinned commit:

- `xtool` exists, its feature gate, its flags, the order `--endpoint ... file upload --output ... FILES` (upstream test uses it)
- `local://` goes to `LocalClient`; directory layout; file names; temp-file naming (`.name.<random>.tmp`, `safe_file_creator.rs` L84-L85)
- the JSON structs and field names behind `--output`
- env var `HF_XET_DATA_MAX_CONCURRENT_FILE_INGESTION` (`xet_config.rs` L535) and that `file upload` takes the ingestion semaphore (`file_upload_session.rs` L353-L355)
- telemetry is switched off by `DO_NOT_TRACK` (`config/groups/telemetry.rs` L13-L15); it is only sent by the remote client anyway
- upstream CI toolchain is Rust 1.95.0 (`.github/workflows/ci.yml` L42); `Cargo.lock` is committed

Run locally (plumbing only, stub `cargo` + stub `xtool`): file selection, clone by commit
hash, the three-step build fallback, byte sums, xorb deletion mode, JSON parsing, failure
exit code.

Best guess, needs the first real run to confirm:

1. That `cargo build -p hf-xet --bin xtool --features internal-tools` compiles as is. Upstream
   CI only builds `xtool` with `--features "strict simulation internal-tools ..."` (`ci.yml` L93).
   The `xtool` sources have no feature conditionals, so it should; the script retries with
   `internal-tools,simulation` if not.
2. That `--locked` works (falls back to an unlocked build if not).
3. `CARGO_PROFILE_RELEASE_LTO=thin` and `CARGO_PROFILE_RELEASE_DEBUG=0` (build speed only).
4. Build prerequisites on the runner (C compiler, cmake for the TLS library).
5. The exact JSON spelling inside `dedup_metrics` (plain serde derive, so the Rust field names are expected).
6. Deleting xorb files during the run (`XET_REAP`).
7. Build time and throughput: not measured.
