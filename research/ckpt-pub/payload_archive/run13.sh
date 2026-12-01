#!/usr/bin/env bash
# package round: build and install the Python package from source on this system, run its tests, compress and restore a real model file
cd "$(dirname "$0")"
PY=python3; command -v python3 > /dev/null 2>&1 || PY=python
echo "system: $(uname -s) $(uname -m); $($PY --version 2>&1)"
$PY -m pip install --quiet numpy > /dev/null 2>&1
( cd pkg && $PY -m pip install . 2>&1 | tail -2 )
mkdir -p run && cd run
$PY -c "import mlcodec, os; print('installed mlcodec', mlcodec.__version__, 'library', os.path.basename(mlcodec._lib._name))" || { echo "IMPORT FAILED"; exit 1; }
$PY ../pkg/tests/test_roundtrip.py || echo "TESTS FAILED"
for s in 100000 101000; do curl -sL --fail -o p$s.safetensors "https://huggingface.co/EleutherAI/pythia-70m/resolve/step$s/model.safetensors" || echo "DOWNLOAD FAILED $s"; done
echo "single file:";            $PY -m mlcodec check p101000.safetensors
echo "against previous:";       $PY -m mlcodec check p101000.safetensors -b p100000.safetensors
echo "against previous, compact:"; $PY -m mlcodec check p101000.safetensors -b p100000.safetensors --compact
$PY -m mlcodec compress p101000.safetensors -b p100000.safetensors -o c.fdlt && $PY -m mlcodec decompress c.fdlt -b p100000.safetensors -o back.safetensors && cmp p101000.safetensors back.safetensors && echo "command line round trip: identical file"
echo "ALL DONE"
