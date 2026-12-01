#!/usr/bin/env bash
# application round: the Python module on real ML data
cd "$(dirname "$0")"
gcc -O3 -pthread -shared -fPIC -o libfdl4.so fdl4.c || { echo "LIB COMPILE FAILED"; exit 1; }
gcc -O3 -pthread -DFDL4_MAIN -o fdl4 fdl4.c || echo "SELFTEST COMPILE FAILED"
python3 -m pip install --quiet pyarrow zstandard > /dev/null 2>&1 || true
python3 mlcodec.py || echo "MODULE SELF-TEST FAILED"
python3 apply_bench.py
