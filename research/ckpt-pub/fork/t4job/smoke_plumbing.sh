#!/usr/bin/env bash
# Smoke test of the plumbing, not of the measurement: runs all.sh end to end against STUBS of python, git, cmake, pip
# and the model downloads, so every step's command string is really parsed and executed by bash in seconds.
# It would have caught all four of today's failures: the mangled quoting of the build command, the second copy deleting
# the build directory, a stale .failed marker, and a step that silently never ran.
# usage: bash smoke_plumbing.sh   (prints PASS or the first failure)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; MAIN=${1:-all.sh}; COLL=${2:-collect.py}
W=$(mktemp -d); S="$W/stub"; mkdir -p "$S" "$W/content"
cat > "$S/python" <<'EOF'
#!/usr/bin/env bash
# fake python: answers the two things all.sh asks it (a model path, a capability) and succeeds otherwise
for a in "$@"; do case "$a" in *snapshot_download*) echo "/content/fake-model"; exit 0;; *get_device_capability*) echo 75; exit 0;;
  *mlr_version*|*replay*) echo "mlreplay 2"; exit 0;; esac; done
case "${1:-}" in *ours_gen.py|*llama_arms.py) echo "fake measurement $*"; exit 0;; esac
exit 0
EOF
for c in git cmake pip nvidia-smi tar cc; do printf '#!/usr/bin/env bash\necho "stub %s $*"\nexit 0\n' "$c" > "$S/$c"; done
printf '#!/usr/bin/env bash\necho "stub nvidia-smi"\nexit 0\n' > "$S/nvidia-smi"
chmod +x "$S"/*
cp "$HERE/$MAIN" "$W/content/"; [ -f "$HERE/build.sh" ] && cp "$HERE/build.sh" "$W/content/"
# build.sh is stubbed too: the real one needs a CUDA toolchain, which this test is not about
printf '#!/usr/bin/env bash\necho "stub build for arch ${1:-auto}"\nmkdir -p /dev/null\nexit 0\n' > "$W/content/build.sh"
sed -i "s#/content#$W/content#g" "$W/content/$MAIN" "$W/content/build.sh"
export PATH="$S:$PATH"
fail() { echo "SMOKE FAILED: $1"; echo "--- log:"; tail -25 "$W/content/jobs/all.log" 2>/dev/null; exit 1; }
bash "$W/content/$MAIN" || fail "all.sh exited non-zero"
L="$W/content/jobs/all.log"
grep -q "ALLFINISHED" "$L" || fail "did not reach the end"
# STEPS (env) lists the steps a chain must complete when they are generated in a loop; else the top-level "step" lines
ALLSTEPS="${STEPS:-$(grep -o "^step [a-z_]*" "$HERE/$MAIN" | cut -d" " -f2 | tr '\n' ' ')}"
for s in $ALLSTEPS; do
  [ -f "$W/content/jobs/$s.ok" ] || fail "step $s left no .ok marker (it never ran, or it failed)"
done
grep -qi "syntax error\|unexpected\|command not found" "$L" && fail "bash complained inside a step"
# second copy must refuse to run while the first holds the lock
mkdir -p "$W/content/jobs/.lock"                                  # pretend a copy is running
bash "$W/content/$MAIN" > /dev/null 2>&1
grep -q "another .* is already running" "$L" || fail "a second copy was NOT refused while the lock was held"
rmdir "$W/content/jobs/.lock"
# a stale failure marker must not stop a fresh run
T2=$(echo $ALLSTEPS | cut -d" " -f2); [ -n "$T2" ] || fail "the chain has fewer than two steps to test the stale marker on"; touch "$W/content/jobs/$T2.failed"; rm -f "$W/content/jobs/$T2.ok"
bash "$W/content/$MAIN" > /dev/null 2>&1 || fail "a stale .failed marker stopped a fresh run"
[ -f "$W/content/jobs/$T2.ok" ] || fail "step $T2 did not re-run after a stale failure marker"
[ -f "$W/content/jobs/$T2.failed" ] && fail "the stale .failed marker was not cleared"
echo "SMOKE PASS: every step of all.sh ran, markers correct, no quoting error, stale marker cleared"
rm -rf "$W"

# static: every file the chain reads is uploaded
python "$HERE/check_uploads.py" "$COLL" "$MAIN" || exit 1
