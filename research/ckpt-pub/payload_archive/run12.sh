#!/usr/bin/env bash
# round 10: fdl4 library with the fast profile (prefix codes, 8 streams) and the compact profile, gcc and clang, against ZipNN; then the application test
cd "$(dirname "$0")"
EX=""
for comp in clang; do command -v $comp > /dev/null || continue
  $comp -O3 -pthread -DFDL4_MAIN -o fdl4_$comp fdl4.c 2> cc_$comp.log && EX="$EX,fdl4_$comp" || { echo "COMPILE FAILED $comp"; head -5 cc_$comp.log; }; done
EX=${EX#,}
CC1=clang; command -v clang > /dev/null || CC1=gcc
$CC1 -O3 -pthread -shared -fPIC -o libfdl4.so fdl4.c || echo "LIB COMPILE FAILED"
NP=$(nproc); echo "machine: $NP threads; $(lscpu | grep -m1 'Model name' | sed 's/.*: *//'); $(uname -m); $(gcc --version | head -1); $(clang --version 2>/dev/null | head -1)"
for s in 100000 101000; do curl -sL --fail -o p$s.st "https://huggingface.co/EleutherAI/pythia-70m/resolve/step$s/model.safetensors" || echo "DOWNLOAD FAILED $s"; done
python3 prep.py p100000.st p101000.st x 1; rm -f p*.st
for rev in stage1-step247000-tokens1036B stage1-step248000-tokens1041B; do curl -sL --fail -r 0-700000000 -o o_$rev.st "https://huggingface.co/allenai/OLMo-2-1124-7B/resolve/$rev/model-00003-of-00006.safetensors" || echo "DOWNLOAD FAILED $rev"; done
python3 - <<'PY'
import struct, json
for rev, out in (("stage1-step247000-tokens1036B", "o_r32.bin"), ("stage1-step248000-tokens1041B", "o_t32.bin")):
    f = open("o_%s.st" % rev, "rb"); n = struct.unpack("<Q", f.read(8))[0]; f.seek(8 + n); open(out, "wb").write(f.read(1 << 29))
PY
rm -f o_*.st
cat > sets.txt <<'S'
7B model (OLMo-2), true 32-bit, 512 MB|32|o_t32.bin|o_r32.bin|float32
Pythia-70m as stored: 16-bit values in 32-bit, 282 MB|32|x_t32.bin|x_r32.bin|float32
Pythia-70m in 16-bit form, 141 MB|16|x_t16.bin|x_r16.bin|float16
S
python3 bench_srv2.py "$NP" "$EX"
rm -f o_*.bin x_*.bin
echo; echo "ALL DONE"
