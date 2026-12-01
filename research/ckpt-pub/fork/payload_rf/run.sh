#!/usr/bin/env bash
# fork run 6: estimate of coding a sign flip directly (variant D), next to ours and the two extra bits (C).
cd "$(dirname "$0")"
OS="$(uname -s)-$(uname -m)"; echo "system: $OS"
[ "$OS" = "Linux-x86_64" ] || { echo "not needed on this system"; exit 0; }
echo "machine: $(nproc) threads; RAM $(free -g | awk '/Mem:/{print $2}') GB"
W="$PWD/work"; mkdir -p "$W"
python3 -m pip install --quiet numpy > /dev/null 2>&1
python3 -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu > /dev/null 2>&1 || python3 -m pip install --quiet torch > /dev/null 2>&1
timeout 4800 python3 est2.py rows "$W" 2>&1 | grep -av "Warning"
echo "ALL DONE"
