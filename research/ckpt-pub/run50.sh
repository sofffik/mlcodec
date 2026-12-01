#!/usr/bin/env bash
# round 50: baselines and ablation for the paper, one machine (Linux x86-64), one thread for timings.
cd "$(dirname "$0")"
echo "system: $(uname -s) $(uname -m)"
[ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ] || { echo "not needed on this system"; exit 0; }
sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc > /dev/null 2>&1
PY=python3
$PY -m pip install --quiet numpy zstandard safetensors cython setuptools zipnn > /dev/null 2>&1
$PY -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu > /dev/null 2>&1
git clone --quiet --depth 1 https://github.com/ningwanyi/FM-Delta.git fmdelta 2>&1 | tail -1
( cd fmdelta && $PY -m pip install --quiet -r requirements.txt > /dev/null 2>&1; cython -3 --fast-fail --cplus ./fmd.pyx > cy.log 2>&1 || $PY -m cython -3 --fast-fail --cplus ./fmd.pyx >> cy.log 2>&1; $PY setup.py install > inst.log 2>&1; echo "FM-Delta build: $(tail -1 inst.log | cut -c1-120)"; cd .. ; $PY -c "import fmd, numpy as np; b=np.arange(8,dtype=np.float16); print('FM-Delta import ok', len(fmd.compress_param(b, b+np.float16(0.5))))" 2>&1 | tail -1 )
echo "FM-Delta commit: $(cd fmdelta && git rev-parse --short HEAD)"
mkdir -p work && cd work && cp -r ../abl_* . && BUDGET_MIN=170 $PY ../paper_bench.py 2>&1 | grep -av "Warning\|warn("
echo "ALL DONE"
