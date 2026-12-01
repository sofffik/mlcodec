#!/usr/bin/env bash
# round 32: prediction rules read off the data (no optimizer names) in the checkpoint writer. The C source is that of round 30.
# Package tests on every system; real Adam checkpoints of a Pythia-70m fine-tune on Linux x86: plain / rules by name / + rules from the data.
cd "$(dirname "$0")"
PY=python3; command -v python3 > /dev/null 2>&1 || PY=python
echo "system: $(uname -s) $(uname -m); $($PY --version 2>&1)"
$PY -m pip install --quiet numpy > /dev/null 2>&1
if [ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ]; then $PY -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu > /dev/null 2>&1; $PY -m pip install --quiet transformers > /dev/null 2>&1; fi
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
