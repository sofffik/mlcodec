#!/usr/bin/env bash
# round 17: one question. A bfloat16 model through the module at the turbo profile (level 2) against ZipNN.
cd "$(dirname "$0")"
PY=python3; command -v python3 > /dev/null 2>&1 || PY=python
echo "system: $(uname -s) $(uname -m)"
[ "$(uname -s)" = "Linux" ] || { echo "not needed on this system"; exit 0; }
echo "machine: $(nproc) threads; $(lscpu | grep -m1 'Model name' | sed 's/.*: *//')"
$PY -m pip install --quiet numpy > /dev/null 2>&1
( cd pkg && $PY -m pip install . 2>&1 | tail -1 )
mkdir -p run && cd run
curl -sL --fail -o base.safetensors "https://huggingface.co/HuggingFaceTB/SmolLM2-360M/resolve/main/model.safetensors" && curl -sL --fail -o ft.safetensors "https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/resolve/main/model.safetensors" || echo "DOWNLOAD FAILED"
for lv in 2 0; do $PY ../module_speed.py "SmolLM2-360M-Instruct against its base (bfloat16)" ft.safetensors base.safetensors $lv 2>&1 | grep -av "FutureWarning\|warnings.warn"; done
echo "ALL DONE"
