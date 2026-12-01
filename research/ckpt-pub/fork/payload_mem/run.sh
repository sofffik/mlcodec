#!/usr/bin/env bash
# fork run 8: memory needed to save a checkpoint (five ways), on a 15 GB machine, tensors in RAM.
cd "$(dirname "$0")"
OS="$(uname -s)-$(uname -m)"; echo "system: $OS"
[ "$OS" = "Linux-x86_64" ] || { echo "not needed on this system"; exit 0; }
echo "machine: $(nproc) threads; RAM $(free -g | awk '/Mem:/{print $2}') GB, free $(free -g | awk '/Mem:/{print $7}') GB"
W="$PWD/work"; mkdir -p "$W"
python3 -m pip install --quiet numpy psutil > /dev/null 2>&1
python3 -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu > /dev/null 2>&1 || python3 -m pip install --quiet torch > /dev/null 2>&1
( cd pkg && python3 -m pip install . 2>&1 | tail -1 )
for M in 60 180; do for sc in plain single writer lightning fromfile; do timeout 1500 python3 memtest.py $sc $M "$W" cpu 2>&1 | grep -av "Warning" | tail -5; done; done
echo "ALL DONE"
