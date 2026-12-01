#!/usr/bin/env bash
# round 15: final merged source. Every system: self-test build (checksum known answer, damaged inputs), package install + tests.
# Linux also: address/undefined and thread sanitizers, speed old (round 12) vs new vs ZipNN, whole checkpoints through the module.
cd "$(dirname "$0")"
PY=python3; command -v python3 > /dev/null 2>&1 || PY=python
echo "system: $(uname -s) $(uname -m); $($PY --version 2>&1)"
$PY -m pip install --quiet numpy > /dev/null 2>&1
CC=""; for c in clang gcc cc; do if command -v $c > /dev/null 2>&1; then CC=$c; break; fi; done
echo "C compiler: $CC $($CC --version 2>/dev/null | head -1)"
$PY mk_small.py
echo; echo "######## 0. self-test build on this system: checksum known answer, exact round trip, 300 damaged inputs per case ########"
if $CC -O3 -pthread -DFDL4_MAIN -o fdl4_self new/fdl4.c 2> cc_self.log; then
  for a in "32 g32t.bin g32r.bin" "32 g32t.bin -" "16 g16t.bin g16r.bin" "16 g16t.bin -" "32 grnd.bin -"; do for lv in 0 1 2; do
    ./fdl4_self $a 2 0 $lv 300 > s.out 2>&1; rc=$?
    echo "  level $lv, $a: $(grep -a 'BIT-EXACT\|FAILED\|MISMATCH' s.out | sed 's/enc_MBps.*code_hash/hash/' | head -1) | $(grep -a 'damaged-input' s.out | sed 's/damaged-input test: //') [exit $rc]"
  done; done
else echo "  SELF-TEST BUILD FAILED"; head -5 cc_self.log; fi
if [ "$(uname -s)" = "Linux" ]; then
  NP=$(nproc); echo; echo "machine: $NP threads; $(lscpu | grep -m1 'Model name' | sed 's/.*: *//'); $(clang --version 2>/dev/null | head -1)"
  clang -O3 -pthread -DFDL4_MAIN -o fdl4_old old/fdl4.c || echo "COMPILE FAILED old"
  clang -O3 -pthread -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -DFDL4_MAIN -o fdl4_new new/fdl4.c 2> cc_new.log || echo "COMPILE FAILED new"
  echo "compiler warnings for the new source: $(grep -c warning cc_new.log)"; grep warning cc_new.log | head -5
  clang -O1 -g -pthread -fsanitize=address,undefined -fno-sanitize-recover=all -DFDL4_MAIN -o fdl4_san new/fdl4.c || echo "COMPILE FAILED sanitizer build"
  clang -O1 -g -pthread -fsanitize=thread -DFDL4_MAIN -o fdl4_tsan new/fdl4.c || echo "COMPILE FAILED thread sanitizer build"
  for s in 100000 101000; do curl -sL --fail -o p$s.st "https://huggingface.co/EleutherAI/pythia-70m/resolve/step$s/model.safetensors" || echo "DOWNLOAD FAILED $s"; done
  cp p100000.st keep100000.safetensors; cp p101000.st keep101000.safetensors
  $PY prep.py p100000.st p101000.st x 1; rm -f p*.st
  for rev in stage1-step247000-tokens1036B stage1-step248000-tokens1041B; do curl -sL --fail -r 0-700000000 -o o_$rev.st "https://huggingface.co/allenai/OLMo-2-1124-7B/resolve/$rev/model-00003-of-00006.safetensors" || echo "DOWNLOAD FAILED $rev"; done
  $PY cut_olmo.py
  rm -f o_*.st
  echo; echo "######## 1. address + undefined-behaviour sanitizers on damaged inputs: 1,200,003 values = 2 blocks, 1000 trials each ########"
  head -c 2400006 x_t16.bin > s16t.bin; head -c 2400006 x_r16.bin > s16r.bin; head -c 4800012 x_t32.bin > s32t.bin; head -c 4800012 x_r32.bin > s32r.bin; head -c 4800012 o_t32.bin > q32t.bin; head -c 4800012 o_r32.bin > q32r.bin
  SANFAIL=0
  for lv in 0 1 2; do for a in "16 s16t.bin s16r.bin" "16 s16t.bin -" "32 s32t.bin s32r.bin" "32 s32t.bin -" "32 q32t.bin q32r.bin" "32 q32t.bin -" "32 grnd.bin -"; do
    ./fdl4_san $a 1 0 $lv 1000 > san.out 2> san.err; rc=$?
    echo "  level $lv, $a: $(grep -a 'damaged-input' san.out | sed 's/damaged-input test: //') [exit $rc]"
    if [ $rc -ne 0 ]; then SANFAIL=1; grep -a "ERROR\|SUMMARY\|runtime error" san.err | head -4; grep -a "FAILED\|MISMATCH" san.out | head -2; fi
  done; done
  for a in "16 s16t.bin s16r.bin" "32 q32t.bin q32r.bin"; do
    ./fdl4_san $a 4 0 0 400 > san.out 2> san.err; rc=$?
    echo "  4 threads, level 0, $a: $(grep -a 'damaged-input' san.out | sed 's/damaged-input test: //') [exit $rc]"
    if [ $rc -ne 0 ]; then SANFAIL=1; grep -a "ERROR\|SUMMARY\|runtime error" san.err | head -4; fi
  done
  if [ $SANFAIL -eq 0 ]; then echo "  address/undefined sanitizer verdict: CLEAN"; else echo "  address/undefined sanitizer verdict: PROBLEMS FOUND"; fi
  echo; echo "######## 2. thread sanitizer: 4 threads, 5 blocks, encode + decode + 100 damaged inputs ########"
  head -c 20000040 o_t32.bin > t32t.bin; head -c 20000040 o_r32.bin > t32r.bin; head -c 10000020 x_t16.bin > t16t.bin; head -c 10000020 x_r16.bin > t16r.bin
  TSFAIL=0
  for lv in 0 1 2; do for a in "32 t32t.bin t32r.bin" "32 t32t.bin -" "16 t16t.bin t16r.bin"; do
    ./fdl4_tsan $a 4 1 $lv 100 > ts.out 2> ts.err; rc=$?
    echo "  level $lv, $a: $(grep -a 'BIT-EXACT\|FAILED\|MISMATCH' ts.out | sed 's/enc_MBps.*code_hash/hash/' | head -1) | $(grep -a 'damaged-input' ts.out | sed 's/damaged-input test: //') | data races reported: $(grep -c 'WARNING: ThreadSanitizer' ts.err) [exit $rc]"
    if [ $rc -ne 0 ] || grep -q 'WARNING: ThreadSanitizer' ts.err; then TSFAIL=1; grep -a -A6 "WARNING: ThreadSanitizer" ts.err | head -14; fi
  done; done
  if [ $TSFAIL -eq 0 ]; then echo "  thread sanitizer verdict: CLEAN"; else echo "  thread sanitizer verdict: PROBLEMS FOUND"; fi
  echo "  same bytes at 1 and 4 threads: $(for th in 1 4; do ./fdl4_new 32 t32t.bin t32r.bin $th 0 0 | sed 's/.*code_hash=\([0-9a-f]*\).*/\1/'; done | sort -u | wc -l) distinct output(s)"
  echo; echo "######## 3. speed: old = round 12 source (no input checks, no checksum), new = final source ########"
  printf '%s\n' "7B model (OLMo-2), true 32-bit, 512 MB|32|o_t32.bin|o_r32.bin|float32" "Pythia-70m as stored: 16-bit values in 32-bit, 282 MB|32|x_t32.bin|x_r32.bin|float32" "Pythia-70m in 16-bit form, 141 MB|16|x_t16.bin|x_r16.bin|float16" > sets.txt
  $PY bench_srv3.py "$NP" "fdl4_old,fdl4_new"
  rm -f o_*.bin x_*.bin s*.bin q*.bin t*.bin
fi
echo; echo "######## 4. package: install from source, run its tests ########"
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
  echo; echo "######## 5. whole checkpoints through the Python module ########"
  echo "command line, single file:";      $PY -m mlcodec check ../keep101000.safetensors
  echo "command line, against previous:"; $PY -m mlcodec check ../keep101000.safetensors -b ../keep100000.safetensors
  $PY ../module_speed.py "Pythia-70m, step 101000 against step 100000" ../keep101000.safetensors ../keep100000.safetensors
  rm -f ../keep*.safetensors
  curl -sL --fail -o base.safetensors "https://huggingface.co/HuggingFaceTB/SmolLM2-360M/resolve/main/model.safetensors" && curl -sL --fail -o ft.safetensors "https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/resolve/main/model.safetensors" && $PY ../module_speed.py "SmolLM2-360M-Instruct against its base model (fine-tune, bfloat16)" ft.safetensors base.safetensors || echo "SmolLM2 part failed"
fi
echo; echo "ALL DONE"
