#!/usr/bin/env bash
# round 22: where does the time go? Phase timings of the 16-bit planes coder on x86 and ARM, one thread.
cd "$(dirname "$0")"
echo "system: $(uname -s) $(uname -m)"
[ "$(uname -s)" = "Linux" ] || { echo "not needed on this system"; exit 0; }
echo "machine: $(nproc) threads; $(lscpu | grep -m1 'Model name' | sed 's/.*: *//'); $(clang --version | head -1)"
python3 -m pip install --quiet numpy > /dev/null 2>&1
python3 prof4.py new prof && clang -O3 -pthread -DFDL4_MAIN -o fdl4_prof prof/fdl4.c || echo "PROFILE BUILD FAILED"
for s in 100000 101000; do curl -sL --fail -o p$s.st "https://huggingface.co/EleutherAI/pythia-70m/resolve/step$s/model.safetensors" || echo "DOWNLOAD FAILED $s"; done
python3 prep.py p100000.st p101000.st x 1 > /dev/null; rm -f p*.st
python3 -c "
import numpy as np
for a, b in (('x_t32.bin', 'bf_t.bin'), ('x_r32.bin', 'bf_r.bin')):
    (np.fromfile(a, np.uint32) >> 16).astype(np.uint16).tofile(b)
"
for a in "16 x_t16.bin -" "16 bf_t.bin -" "16 x_t16.bin x_r16.bin" "16 bf_t.bin bf_r.bin"; do echo "[$a]"; ./fdl4_prof $a 1 4 0 | sed 's/code_hash=[0-9a-f]* //'; done
echo "ALL DONE"
