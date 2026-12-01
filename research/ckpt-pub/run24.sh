#!/usr/bin/env bash
# round 24: final 16-bit source (vector loops, four-symbol decoder). Hashes on every system, sanitizers, speed against the
# previous build and ZipNN, whole 16-bit models through the module, package tests.
cd "$(dirname "$0")"
PY=python3; command -v python3 > /dev/null 2>&1 || PY=python
echo "system: $(uname -s) $(uname -m); $($PY --version 2>&1)"
$PY -m pip install --quiet numpy > /dev/null 2>&1
CC=""; for c in clang gcc cc; do if command -v $c > /dev/null 2>&1; then CC=$c; break; fi; done
$PY mk_small.py > /dev/null
echo "######## self-test: coded-bytes hash per case (must be the same on every system), 200 damaged inputs each ########"
if $CC -O3 -pthread -DFDL4_MAIN -o fdl4_self new/fdl4.c 2> cc_self.log; then
  for a in "32 g32t.bin g32r.bin" "16 g16t.bin g16r.bin" "16 g16t.bin -" "32 grnd.bin -"; do ./fdl4_self $a 2 0 0 200 > s.out 2>&1; rc=$?
    echo "  $a: $(grep -a 'BIT-EXACT\|FAILED\|MISMATCH' s.out | sed 's/.*pct=\([0-9.]*\).*code_hash=\([0-9a-f]*\).*\(BIT-EXACT\)/\1% \2 \3/' | head -1) | $(grep -a 'damaged-input' s.out | sed 's/.*trials, //') [exit $rc]"; done
else echo "  SELF-TEST BUILD FAILED"; head -5 cc_self.log; fi
if [ "$(uname -s)" = "Linux" ]; then
  NP=$(nproc); echo "machine: $NP threads; $(lscpu | grep -m1 'Model name' | sed 's/.*: *//'); $(clang --version 2>/dev/null | head -1)"
  clang -O3 -pthread -DFDL4_MAIN -o fdl4_prev prev/fdl4.c || echo "COMPILE FAILED prev"
  clang -O3 -pthread -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -DFDL4_MAIN -o fdl4_new new/fdl4.c 2> cc_new.log || echo "COMPILE FAILED new"
  echo "compiler warnings for the new source: $(grep -c warning cc_new.log)"; grep warning cc_new.log | head -4
  clang -O1 -g -pthread -fsanitize=address,undefined -fno-sanitize-recover=all -DFDL4_MAIN -o fdl4_san new/fdl4.c || echo "COMPILE FAILED sanitizer build"
  clang -O1 -g -pthread -fsanitize=thread -DFDL4_MAIN -o fdl4_tsan new/fdl4.c || echo "COMPILE FAILED thread sanitizer build"
  for s in 100000 101000; do curl -sL --fail -o p$s.st "https://huggingface.co/EleutherAI/pythia-70m/resolve/step$s/model.safetensors" || echo "DOWNLOAD FAILED $s"; done
  cp p100000.st keep100000.safetensors; cp p101000.st keep101000.safetensors
  $PY prep.py p100000.st p101000.st x 1 > /dev/null; rm -f p*.st
  $PY mk_bf.py > /dev/null; $PY mk_big.py
  head -c 2400006 x_t16.bin > s16t.bin; head -c 2400006 x_r16.bin > s16r.bin; head -c 4800012 x_t32.bin > s32t.bin; head -c 4800012 x_r32.bin > s32r.bin; head -c 2400006 bf_t.bin > sbt.bin; head -c 2400006 bf_r.bin > sbr.bin
  SANFAIL=0; SANRUNS=0; WRONG=0
  for lv in 0 1; do for a in "16 s16t.bin s16r.bin" "16 s16t.bin -" "16 sbt.bin sbr.bin" "16 sbt.bin -" "32 s32t.bin s32r.bin" "32 s32t.bin -" "16 g16t.bin g16r.bin" "32 g32t.bin g32r.bin" "32 grnd.bin -" "16 grnd.bin -"; do for th in 1 4; do
    ./fdl4_san $a $th 0 $lv 700 > san.out 2> san.err; rc=$?; SANRUNS=$((SANRUNS+1))
    grep -aq " 0 SILENTLY WRONG" san.out || WRONG=$((WRONG+1))
    if [ $rc -ne 0 ]; then SANFAIL=$((SANFAIL+1)); echo "  FAILED level $lv $a threads $th [exit $rc]"; grep -a "ERROR\|SUMMARY\|runtime error" san.err | head -3; grep -a "FAILED\|MISMATCH" san.out | head -2; fi
  done; done; done
  echo "address/undefined sanitizer: $SANRUNS runs of 700 damaged inputs, $SANFAIL with a report, $WRONG without a clean 'silently wrong = 0' line"
  TSFAIL=0; TSRUNS=0
  for lv in 0 1; do for a in "32 b32t.bin b32r.bin" "16 b16t.bin b16r.bin" "16 b16t.bin -"; do
    ./fdl4_tsan $a 4 1 $lv 150 > ts.out 2> ts.err; rc=$?; TSRUNS=$((TSRUNS+1))
    if [ $rc -ne 0 ] || grep -q 'WARNING: ThreadSanitizer' ts.err || ! grep -aq 'BIT-EXACT' ts.out; then TSFAIL=$((TSFAIL+1)); echo "  FAILED level $lv $a [exit $rc]"; grep -a -A4 "WARNING: ThreadSanitizer" ts.err | head -6; fi
  done; done
  echo "thread sanitizer: $TSRUNS runs (4 threads, 5 blocks, encode + decode + 150 damaged inputs), $TSFAIL with a report"
  echo "######## speed on 16-bit data ########"
  printf '%s\n' "float16 (Pythia-70m), 141 MB|16|x_t16.bin|x_r16.bin|float16" "bfloat16 (same weights), 141 MB|16|bf_t.bin|bf_r.bin|float16" > sets.txt
  $PY bench_srv4.py "$NP"
  rm -f x_*.bin s*.bin b*.bin
fi
echo "######## package ########"
if [ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ]; then $PY -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu > /dev/null 2>&1; fi
( cd pkg && $PY -m pip install . 2>&1 | tail -1 )
mkdir -p run && cd run
for t in test_roundtrip test_robustness test_streaming test_torch_ckpt test_integrations test_hooks; do
  $PY ../pkg/tests/$t.py > t.out 2>&1; rc=$?
  echo "  $t: exit $rc; $(grep -a 'passed\|PASS:' t.out | tail -1)"
  if [ $rc -ne 0 ]; then grep -a "FAIL\|BUG\|Error\|assert" t.out | head -6; fi
done
if [ "$(uname -s)" = "Linux" ]; then
  echo "######## whole 16-bit models through the module ########"
  $PY ../module_speed.py "Pythia-70m, step 101000 against step 100000" ../keep101000.safetensors ../keep100000.safetensors 0 2>&1 | grep -av "FutureWarning\|warnings.warn"
  rm -f ../keep*.safetensors
  curl -sL --fail -o base.safetensors "https://huggingface.co/HuggingFaceTB/SmolLM2-360M/resolve/main/model.safetensors" && curl -sL --fail -o ft.safetensors "https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/resolve/main/model.safetensors" || echo "DOWNLOAD FAILED"
  $PY ../module_speed.py "SmolLM2-360M-Instruct against its base (bfloat16)" ft.safetensors base.safetensors 0 2>&1 | grep -av "FutureWarning\|warnings.warn"
fi
echo "ALL DONE"
