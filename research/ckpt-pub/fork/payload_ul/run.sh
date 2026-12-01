#!/usr/bin/env bash
# fork run 2: our codec on the rows of ULPack's Table 2 (arXiv 2610.14184), their protocol (preceding checkpoint as
# reference, one thread). x86: Amber, Pythia-70m, MultiBERTs, BLOOM 10k and 1k spacing. ARM: BLOOM 5k spacing.
cd "$(dirname "$0")"
OS="$(uname -s)-$(uname -m)"; echo "system: $OS"
[ "$(uname -s)" = "Linux" ] || { echo "not needed on this system"; exit 0; }
echo "machine: $(nproc) threads; $(lscpu | grep -m1 'Model name' | sed 's/.*: *//'); RAM $(free -g | awk '/Mem:/{print $2}') GB"
free_gb() { df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc '0-9'; }
W="$PWD/work"; mkdir -p "$W"
if [ -d /mnt ] && [ "$(free_gb /mnt)" -gt "$(free_gb "$W")" ]; then sudo mkdir -p /mnt/w && sudo chown "$(id -u)" /mnt/w && W=/mnt/w; fi
if [ "$(free_gb "$W")" -lt 18 ]; then sudo rm -rf /usr/share/dotnet /opt/ghc /usr/local/lib/android /opt/hostedtoolcache/CodeQL > /dev/null 2>&1; fi
echo "work dir $W, free $(free_gb "$W") GB"
python3 -m pip install --quiet numpy safetensors > /dev/null 2>&1
python3 -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu > /dev/null 2>&1 || python3 -m pip install --quiet torch > /dev/null 2>&1
( cd pkg && python3 -m pip install . 2>&1 | tail -1 )
if [ "$OS" = "Linux-x86_64" ]; then
  timeout 1500 python3 ulpack_rows.py small "$W" 2>&1 | grep -av "Warning\|warn("
  timeout 3600 python3 ulpack_rows.py bloom10k_1k "$W" 2>&1 | grep -av "Warning\|warn("
else
  timeout 4500 python3 ulpack_rows.py bloom5k "$W" 2>&1 | grep -av "Warning\|warn("
fi
echo "ALL DONE"
