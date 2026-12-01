#!/usr/bin/env bash
# round 44: the same with a LADDER of fixed-width streams (2-4-8-16 bits, exceptions taken in order, no positions).
# round 41 was: for the real fine-tunes of round 36, what a card WITHOUT any decoder would hold: fixed-width steps added to the base.
cd "$(dirname "$0")"
echo "system: $(uname -s) $(uname -m)"
[ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ] || { echo "not needed on this system"; exit 0; }
PY=python3
$PY -m pip install --quiet numpy > /dev/null 2>&1
( cd pkg && $PY -m pip install . 2>&1 | tail -1 )
mkdir -p work && cd work
$PY ../ft_density.py 2>&1 | grep -av "Warning\|warn("
echo "ALL DONE"
