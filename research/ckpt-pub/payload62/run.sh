#!/usr/bin/env bash
# round 62: the honest cost of coding token ids - sequential adaptive (model cost included), hashed contexts, held-out.
cd "$(dirname "$0")"
S="$(uname -s)-$(uname -m)"; echo "system: $S"
[ "$S" = "Linux-x86_64" ] || { echo "not needed on this system"; exit 0; }
python3 -m venv env && . env/bin/activate; PY=python
$PY -m pip install --quiet "numpy>=2" zstandard transformers datasets > /dev/null 2>&1
echo "cpu: $(lscpu | grep -m1 'Model name' | sed 's/.*: *//'), $(nproc) threads"
$PY tokens.py Qwen/Qwen2.5-0.5B-Instruct 64 2>&1 | grep -v "Warning\|warn(\|^ *$\|it/s\]"
$PY tokens.py HuggingFaceTB/SmolLM2-360M 64 2>&1 | grep -v "Warning\|warn(\|^ *$\|it/s\]"
echo "ALL DONE"
