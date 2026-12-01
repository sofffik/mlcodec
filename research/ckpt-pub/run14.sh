#!/usr/bin/env bash
# round 14: merged source (checked decoder, block checksums, SHORT8 tail fix). Linux: sanitizer run on damaged inputs, then speed
# old (round 12) / new / new without SHORT8 against ZipNN. Every system: install the package from source and run its tests.
cd "$(dirname "$0")"
PY=python3; command -v python3 > /dev/null 2>&1 || PY=python
echo "system: $(uname -s) $(uname -m); $($PY --version 2>&1)"
if [ "$(uname -s)" = "Linux" ]; then
  NP=$(nproc); echo "machine: $NP threads; $(lscpu | grep -m1 'Model name' | sed 's/.*: *//'); $(clang --version 2>/dev/null | head -1)"
  clang -O3 -pthread -DFDL4_MAIN -o fdl4_old old/fdl4.c || echo "COMPILE FAILED old"
  clang -O3 -pthread -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -DFDL4_MAIN -o fdl4_new new/fdl4.c 2> cc_new.log || echo "COMPILE FAILED new"
  echo "compiler warnings for the new source: $(grep -c warning cc_new.log)"; grep warning cc_new.log | head -5
  clang -O3 -pthread -DFDL4_MAIN -DSHORT8=0 -o fdl4_noshort8 new/fdl4.c || echo "COMPILE FAILED noshort8"
  clang -O1 -g -pthread -fsanitize=address,undefined -fno-sanitize-recover=all -DFDL4_MAIN -o fdl4_san new/fdl4.c || echo "COMPILE FAILED sanitizer build"
  for s in 100000 101000; do curl -sL --fail -o p$s.st "https://huggingface.co/EleutherAI/pythia-70m/resolve/step$s/model.safetensors" || echo "DOWNLOAD FAILED $s"; done
  cp p100000.st keep100000.safetensors; cp p101000.st keep101000.safetensors
  $PY prep.py p100000.st p101000.st x 1; rm -f p*.st
  for rev in stage1-step247000-tokens1036B stage1-step248000-tokens1041B; do curl -sL --fail -r 0-700000000 -o o_$rev.st "https://huggingface.co/allenai/OLMo-2-1124-7B/resolve/$rev/model-00003-of-00006.safetensors" || echo "DOWNLOAD FAILED $rev"; done
  $PY cut_olmo.py
  rm -f o_*.st
  echo; echo "######## 1. sanitizer build (address + undefined behaviour) on damaged inputs: 1,200,003 values = 2 blocks ########"
  head -c 2400006 x_t16.bin > s16t.bin; head -c 2400006 x_r16.bin > s16r.bin; head -c 4800012 x_t32.bin > s32t.bin; head -c 4800012 x_r32.bin > s32r.bin; head -c 4800012 o_t32.bin > q32t.bin; head -c 4800012 o_r32.bin > q32r.bin
  SANFAIL=0
  for lv in 0 1 2; do for a in "16 s16t.bin s16r.bin" "16 s16t.bin -" "32 s32t.bin s32r.bin" "32 s32t.bin -" "32 q32t.bin q32r.bin" "32 q32t.bin -"; do
    ./fdl4_san $a 1 0 $lv 1500 > san.out 2> san.err; rc=$?
    echo "  level $lv, $a: $(grep -a 'damaged-input' san.out | sed 's/damaged-input test: //') [exit $rc]"
    if [ $rc -ne 0 ]; then SANFAIL=1; grep -a "ERROR\|SUMMARY\|runtime error" san.err | head -4; grep -a "FAILED\|MISMATCH" san.out | head -2; fi
  done; done
  for a in "16 s16t.bin s16r.bin" "32 q32t.bin q32r.bin"; do
    ./fdl4_san $a 4 0 0 400 > san.out 2> san.err; rc=$?
    echo "  4 threads, level 0, $a: $(grep -a 'damaged-input' san.out | sed 's/damaged-input test: //') [exit $rc]"
    if [ $rc -ne 0 ]; then SANFAIL=1; grep -a "ERROR\|SUMMARY\|runtime error" san.err | head -4; fi
  done
  if [ $SANFAIL -eq 0 ]; then echo "  sanitizer verdict: CLEAN"; else echo "  sanitizer verdict: PROBLEMS FOUND"; fi
  echo; echo "######## 2. speed: old = round 12 source, new = merged source, noshort8 = new built with -DSHORT8=0 ########"
  printf '%s\n' "7B model (OLMo-2), true 32-bit, 512 MB|32|o_t32.bin|o_r32.bin|float32" "Pythia-70m as stored: 16-bit values in 32-bit, 282 MB|32|x_t32.bin|x_r32.bin|float32" "Pythia-70m in 16-bit form, 141 MB|16|x_t16.bin|x_r16.bin|float16" > sets.txt
  $PY bench_srv3.py "$NP" "fdl4_old,fdl4_new,fdl4_noshort8"
  rm -f o_*.bin x_*.bin s*.bin q*.bin
fi
echo; echo "######## 3. package: install from source, run its tests ########"
$PY -m pip install --quiet numpy > /dev/null 2>&1
if [ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ]; then
  $PY -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu > /dev/null 2>&1 && echo "torch installed for the tests: $($PY -c 'import torch; print(torch.__version__)')"
fi
( cd pkg && $PY -m pip install . 2>&1 | tail -1 )
mkdir -p run && cd run
$PY -c "import mlcodec, os; print('installed mlcodec', mlcodec.__version__, 'library', os.path.basename(mlcodec._lib._name))" || { echo "IMPORT FAILED"; exit 1; }
for t in test_roundtrip test_robustness test_streaming test_torch_ckpt test_integrations test_hooks; do
  $PY ../pkg/tests/$t.py > t.out 2>&1; rc=$?
  echo "  $t: exit $rc; $(grep -a 'passed\|PASS:' t.out | tail -1)"
  if [ $rc -ne 0 ]; then grep -a "FAIL\|BUG\|Error\|assert" t.out | head -6; fi
done
if [ -f ../keep101000.safetensors ]; then
  echo "single file:";      $PY -m mlcodec check ../keep101000.safetensors
  echo "against previous:"; $PY -m mlcodec check ../keep101000.safetensors -b ../keep100000.safetensors
  $PY ../module_speed.py
fi
echo; echo "ALL DONE"
