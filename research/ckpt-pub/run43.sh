#!/usr/bin/env bash
# round 43: round 38 again with block mode 13 in the compact profile.
# round 38 was: our codec on the rows of Table 2 of ULPack (arXiv 2610.14184): same repositories, files, steps and pairs.
cd "$(dirname "$0")"
echo "system: $(uname -s) $(uname -m)"
[ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ] || { echo "not needed on this system"; exit 0; }
PY=python3
echo "RAM $(free -g | awk '/Mem:/{print $2}') GB; free disk $(df -BG --output=avail . | tail -1)"
$PY -m pip install --quiet numpy safetensors > /dev/null 2>&1
$PY -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu > /dev/null 2>&1
( cd pkg && $PY -m pip install . 2>&1 | tail -1 )
mkdir -p work && cd work
BUDGET_MIN=150 $PY ../ulpack_rows.py 2>&1 | grep -av "Warning\|warn("
echo "ALL DONE"
