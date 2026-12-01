#!/usr/bin/env bash
# fork run 7: old codec against the prototype symbol (block mode 5), size and one-thread speed, same machine, same compiler.
cd "$(dirname "$0")"
OS="$(uname -s)-$(uname -m)"; echo "system: $OS"
[ "$(uname -s)" = "Linux" ] || { echo "not needed on this system"; exit 0; }
echo "machine: $(nproc) threads; $(lscpu | grep -m1 'Model name' | sed 's/.*: *//'); RAM $(free -g | awk '/Mem:/{print $2}') GB"
W="$PWD/work"; mkdir -p "$W"
CC=cc; command -v clang > /dev/null 2>&1 && CC=clang
echo "compiler: $CC ($($CC --version | head -1))"
for v in old new; do $CC -O3 -pthread -DFDL4_MAIN -o fdl4_$v $v/src_c/fdl4.c 2>&1 | grep -i "error" | head -5; done
ls -la fdl4_old fdl4_new | awk '{print $5, $9}'
python3 -m pip install --quiet numpy > /dev/null 2>&1
python3 -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu > /dev/null 2>&1 || python3 -m pip install --quiet torch > /dev/null 2>&1
if [ "$OS" = "Linux-x86_64" ]; then PLAN=x86; else PLAN=arm; fi
timeout 5000 python3 speed.py "$W" $PLAN 2>&1 | grep -av "Warning"
echo "ALL DONE"
