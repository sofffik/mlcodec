#!/usr/bin/env bash
# round 31: where did single encode of 16-bit-valued float32 lose 12-15%? Seven source variants along the history, timed interleaved.
cd "$(dirname "$0")"
echo "system: $(uname -s) $(uname -m)"
[ "$(uname -s)" = "Linux" ] || { echo "not needed on this system"; exit 0; }
PY=python3; $PY -m pip install --quiet numpy > /dev/null 2>&1
echo "machine: $(nproc) threads; $(lscpu | grep -m1 'Model name' | sed 's/.*: *//'); $(clang --version 2>/dev/null | head -1)"
VARS="a_029 b_cpu_dispatch c_first_wrappers d_sample_scan e_current f_direct_block16 g_old_test_first"
for v in $VARS; do clang -O3 -pthread -DFDL4_MAIN -o x_$v $v/fdl4.c || echo "COMPILE FAILED $v"; done
for s in 100000 101000; do curl -sL --fail -o p$s.st "https://huggingface.co/EleutherAI/pythia-70m/resolve/step$s/model.safetensors" || echo "DOWNLOAD FAILED $s"; done
$PY prep.py p100000.st p101000.st x 1 > /dev/null; rm -f p*.st
$PY -c "
import numpy as np
a = np.fromfile('x_t32.bin', np.uint32); (a & 0xFFFF0000).astype(np.uint32).tofile('bf32.bin')
r = np.random.default_rng(3); (r.standard_normal(a.size) * 0.02).astype(np.float32).tofile('f32.bin')
print('inputs: %d values each' % a.size)"
echo "variants: a = 0.2.9; b = + run-time AVX2/BMI2 choice, sampled delta table; c = + zero / mixed wrappers (count over every block); d = + sample before counting;"
echo "          e = current (+ cheap check first, dictionary kind); f = e with the narrowed block sent straight to the 16-bit block coder; g = e with the 0.2.9 test placed before the wrapper code"
$PY bench.py "$(echo $VARS | tr ' ' ',')"
echo "ALL DONE"
