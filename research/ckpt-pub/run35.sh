#!/usr/bin/env bash
# round 35: prediction computed in the C library on several threads (round 32 measured +40-75% save time, +32-90% load time).
# Package tests on every system; real Adam checkpoints of a Pythia-70m fine-tune on Linux x86: plain / rules by name / + rules from the data.
cd "$(dirname "$0")"
PY=python3; command -v python3 > /dev/null 2>&1 || PY=python
echo "system: $(uname -s) $(uname -m); $($PY --version 2>&1)"
$PY -m pip install --quiet numpy > /dev/null 2>&1
if [ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ]; then $PY -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu > /dev/null 2>&1; $PY -m pip install --quiet transformers > /dev/null 2>&1; fi
CC=""; for c in clang gcc cc; do if command -v $c > /dev/null 2>&1; then CC=$c; break; fi; done
echo "######## prediction in the library: checksum (same on every system) ########"
$CC -O2 -pthread -I new -o pred_plain pred_san.c 2> cc_pred.log && ./pred_plain || { echo "  BUILD OR RUN FAILED"; head -3 cc_pred.log; }
if [ "$(uname -s)" = "Linux" ]; then clang -O1 -g -pthread -fsanitize=address,undefined -fno-sanitize-recover=all -I new -o pred_asan pred_san.c 2> cc_pred2.log && ./pred_asan > pa.out 2> pa.err; echo "  under address/undefined sanitizers: exit $?; $(cat pa.out | head -1); reports: $(grep -c "ERROR\|runtime error" pa.err)"; fi
echo "######## package ########"
( cd pkg && $PY -m pip install . 2>&1 | tail -1 )
mkdir -p run && cd run
for t in test_roundtrip test_robustness test_streaming test_torch_ckpt test_integrations test_hooks test_checkpoint_parts; do
  $PY ../pkg/tests/$t.py > t.out 2>&1; rc=$?
  echo "  $t: exit $rc; $(grep -a 'passed\|PASS:' t.out | tail -1)"
  if [ $rc -ne 0 ]; then grep -a "FAIL\|BUG\|Error\|assert" t.out | head -6; fi
done
if [ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ]; then
  echo "machine: $(nproc) threads; $(lscpu | grep -m1 'Model name' | sed 's/.*: *//')"
  echo "######## every optimizer of this PyTorch on one toy model (embedding 20000 x 64, half of the rows never used), 10 steps apart ########"
  $PY ../optim_survey.py 10 2>&1 | grep -av "Warning\|warn(\|^$" | cut -c1-140
  echo "######## real Adam checkpoints ########"
  $PY ../test_optim2.py 2>&1 | grep -av "Warning\|warn(\|^$"
fi
echo "ALL DONE"
