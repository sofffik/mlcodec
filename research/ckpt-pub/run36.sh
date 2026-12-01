#!/usr/bin/env bash
# round 36: what one more fine-tuned version costs when its base model is already there (many fine-tunes on one card).
# Models are downloaded on the runner from Hugging Face: three bases, their most downloaded public full fine-tunes.
cd "$(dirname "$0")"
echo "system: $(uname -s) $(uname -m)"
[ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ] || { echo "not needed on this system"; exit 0; }
PY=python3
echo "machine: $(nproc) threads; $(lscpu | grep -m1 'Model name' | sed 's/.*: *//'); RAM $(free -g | awk '/Mem:/{print $2}') GB; free disk $(df -BG --output=avail . | tail -1)"
$PY -m pip install --quiet numpy > /dev/null 2>&1
( cd pkg && $PY -m pip install . 2>&1 | tail -1 )
mkdir -p work && cd work
$PY ../ft_density.py 2>&1 | grep -av "Warning\|warn("
echo "ALL DONE"
