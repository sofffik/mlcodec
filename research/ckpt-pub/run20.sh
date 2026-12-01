#!/usr/bin/env bash
# round 20: one question. Does checkpoint-to-checkpoint compression improve with model size? OLMo-2 1B / 7B / 13B / 32B.
cd "$(dirname "$0")"
echo "system: $(uname -s) $(uname -m)"
[ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ] || { echo "not needed on this system"; exit 0; }
echo "machine: $(nproc) threads; $(lscpu | grep -m1 'Model name' | sed 's/.*: *//')"
clang -O3 -pthread -DFDL4_MAIN -o fdl4_new new/fdl4.c || echo "COMPILE FAILED"
python3 size_test.py 2>&1 | grep -av "FutureWarning\|warnings.warn"
