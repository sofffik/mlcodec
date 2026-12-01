#!/usr/bin/env bash
# fork run 13: C AdamW replay on x86 and ARM (Linux, macOS, Windows): same bytes everywhere?
cd "$(dirname "$0")"
echo "system: $(uname -s)-$(uname -m)"
PY=python3; command -v $PY > /dev/null 2>&1 || PY=python
$PY -m pip install --quiet numpy > /dev/null 2>&1
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*|Windows*) $PY -m pip install --quiet ziglang > /dev/null 2>&1;; esac
( cd pkg && $PY -m pip install . 2>&1 | tail -1 )
$PY crosscheck.py 2>&1 | grep -av "Warning"
echo "ALL DONE"
