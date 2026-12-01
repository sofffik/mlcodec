#!/usr/bin/env bash
# round 53: round 52 with FM-Delta's missing dependency (tqdm), speeds of all four builds, and a training checkpoint with untouched rows.
# (b) fine-tunes stored in another float type compared as served (both cast to the base's 16-bit type).
cd "$(dirname "$0")"
echo "system: $(uname -s) $(uname -m)"
[ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ] || { echo "not needed on this system"; exit 0; }
sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc > /dev/null 2>&1
python3 -m venv env && . env/bin/activate
PY=python
$PY -m pip install --quiet "numpy<2" "cython<3" setuptools wheel zstandard safetensors zipnn tqdm transformers==4.35.2 huggingface_hub==0.20.3 > /dev/null 2>&1
$PY -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu > /dev/null 2>&1
$PY -c "import numpy, Cython, torch; print('numpy', numpy.__version__, 'cython', Cython.__version__, 'torch', torch.__version__)"
git clone --quiet --depth 1 https://github.com/ningwanyi/FM-Delta.git fmdelta
( cd fmdelta && cython -3 --fast-fail --cplus ./fmd.pyx > cy.log 2>&1; echo "cython exit $?"; tail -3 cy.log; $PY setup.py build_ext --inplace > inst.log 2>&1; echo "build exit $?"; grep -a -m5 "error" inst.log | cut -c1-200; cp fmd*.so .. 2>/dev/null; ls fmd*.so 2>/dev/null )
$PY -c "import fmd, numpy as np; b=np.arange(8,dtype=np.float16); c=fmd.compress_param(b, b+np.float16(0.5)); print('FM-Delta import ok', len(c), bool((fmd.decompress_param(c, b)==b+np.float16(0.5)).all()))" 2>&1 | tail -1
echo "FM-Delta commit: $(cd fmdelta && git rev-parse --short HEAD)"
mkdir -p work && cd work && cp -r ../abl_* . && cp ../fmd*.so . 2>/dev/null; BUDGET_MIN=170 PYTHONPATH=.. $PY ../paper_bench.py 2>&1 | grep -av "Warning\|warn("
echo "ALL DONE"
