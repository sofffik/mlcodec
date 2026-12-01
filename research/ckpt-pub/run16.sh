#!/usr/bin/env bash
# round 16: final source after the atomic error flag. Short report: known-answer hashes, sanitizer verdicts, package tests, bf16 model at two profiles.
cd "$(dirname "$0")"
PY=python3; command -v python3 > /dev/null 2>&1 || PY=python
echo "system: $(uname -s) $(uname -m); $($PY --version 2>&1)"
$PY -m pip install --quiet numpy > /dev/null 2>&1
CC=""; for c in clang gcc cc; do if command -v $c > /dev/null 2>&1; then CC=$c; break; fi; done
$PY mk_small.py > /dev/null
echo "######## self-test: coded-bytes hash per case (must equal on every system), damaged inputs ########"
if $CC -O3 -pthread -DFDL4_MAIN -o fdl4_self new/fdl4.c 2> cc_self.log; then
  for a in "32 g32t.bin g32r.bin" "16 g16t.bin -" "32 grnd.bin -"; do ./fdl4_self $a 2 0 0 200 > s.out 2>&1; rc=$?
    echo "  $a: $(grep -a 'BIT-EXACT\|FAILED\|MISMATCH' s.out | sed 's/.*code_hash=\([0-9a-f]*\).*\(BIT-EXACT\)/\1 \2/' | head -1) | $(grep -a 'damaged-input' s.out | sed 's/.*trials, //') [exit $rc]"; done
else echo "  SELF-TEST BUILD FAILED"; head -5 cc_self.log; fi
if [ "$(uname -s)" = "Linux" ]; then
  clang -O1 -g -pthread -fsanitize=address,undefined -fno-sanitize-recover=all -DFDL4_MAIN -o fdl4_san new/fdl4.c || echo "COMPILE FAILED sanitizer build"
  clang -O1 -g -pthread -fsanitize=thread -DFDL4_MAIN -o fdl4_tsan new/fdl4.c || echo "COMPILE FAILED thread sanitizer build"
  $PY mk_big.py
  SANFAIL=0; SANRUNS=0; WRONG=0
  for lv in 0 1 2; do for a in "16 g16t.bin g16r.bin" "16 g16t.bin -" "32 g32t.bin g32r.bin" "32 g32t.bin -" "32 grnd.bin -"; do for th in 1 4; do
    ./fdl4_san $a $th 0 $lv 300 > san.out 2> san.err; rc=$?; SANRUNS=$((SANRUNS+1))
    grep -aq " 0 SILENTLY WRONG" san.out || WRONG=$((WRONG+1))
    if [ $rc -ne 0 ]; then SANFAIL=$((SANFAIL+1)); echo "  FAILED level $lv $a threads $th [exit $rc]"; grep -a "ERROR\|SUMMARY\|runtime error" san.err | head -3; fi
  done; done; done
  echo "address/undefined sanitizer: $SANRUNS runs of 300 damaged inputs, $SANFAIL with a sanitizer report, $WRONG without a clean 'silently wrong = 0' line"
  TSFAIL=0; TSRUNS=0
  for lv in 0 1 2; do for a in "32 b32t.bin b32r.bin" "32 b32t.bin -" "16 b16t.bin b16r.bin" "16 b16t.bin -"; do
    ./fdl4_tsan $a 4 1 $lv 150 > ts.out 2> ts.err; rc=$?; TSRUNS=$((TSRUNS+1))
    if [ $rc -ne 0 ] || grep -q 'WARNING: ThreadSanitizer' ts.err || ! grep -aq 'BIT-EXACT' ts.out; then TSFAIL=$((TSFAIL+1)); echo "  FAILED level $lv $a [exit $rc]"; grep -a -A4 "WARNING: ThreadSanitizer" ts.err | head -6; fi
  done; done
  echo "thread sanitizer: $TSRUNS runs (4 threads, 5 blocks, encode + decode + 150 damaged inputs), $TSFAIL with a report"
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
  curl -sL --fail -o base.safetensors "https://huggingface.co/HuggingFaceTB/SmolLM2-360M/resolve/main/model.safetensors" && curl -sL --fail -o ft.safetensors "https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/resolve/main/model.safetensors" || echo "DOWNLOAD FAILED"
  for lv in 0 2; do $PY ../module_speed.py "SmolLM2-360M-Instruct against its base (bfloat16)" ft.safetensors base.safetensors $lv 2>&1 | grep -av "FutureWarning\|warnings.warn"; done
fi
echo "ALL DONE"
