#!/usr/bin/env bash
# fork run 15: the package with mlcodec.replay, every test file, on Linux x86 / Linux ARM / macOS ARM / Windows x86.
cd "$(dirname "$0")/pkg"
echo "system: $(uname -s)-$(uname -m)"
PY=python3; command -v $PY > /dev/null 2>&1 || PY=python
$PY -m pip install --quiet numpy > /dev/null 2>&1
$PY -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu > /dev/null 2>&1 || $PY -m pip install --quiet torch > /dev/null 2>&1
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*|Windows*) $PY -m pip install --quiet ziglang > /dev/null 2>&1;; esac
$PY build_lib.py 2>&1 | tail -2
echo "replay digest: $($PY tests/test_replay.py --digest 2>&1 | tail -1)"
for f in tests/test_*.py; do s=$(date +%s); out=$($PY "$f" 2>&1 | grep -av "Warning\|warn("); rc=$?; echo "$(basename $f): exit ${PIPESTATUS[0]:-$rc}, $(( $(date +%s) - s )) s, PASS $(echo "$out" | grep -c '\[PASS\]'), BUG $(echo "$out" | grep -c '\[BUG\]'), traceback $(echo "$out" | grep -c 'Traceback') $(echo "$out" | grep -a 'damaged-input' | head -1)"; echo "$out" | grep -a -A3 "Traceback" | head -8; done
echo "ALL DONE"
