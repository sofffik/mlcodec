#!/usr/bin/env bash
# round 61b (numpy pin removed: pyarrow needs numpy 2).
# round 61: two go/no-go measurements. (1) lossless compression of a real KV cache (the prefix-cache store case);
# (2) tokenised training data. CPU only, Linux x86.
cd "$(dirname "$0")"
S="$(uname -s)-$(uname -m)"; echo "system: $S"
[ "$S" = "Linux-x86_64" ] || { echo "not needed on this system"; exit 0; }
sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc /opt/hostedtoolcache/CodeQL > /dev/null 2>&1; df -h / | tail -1
python3 -m venv env && . env/bin/activate; PY=python
$PY -m pip install --quiet "numpy>=2" zstandard transformers datasets > /dev/null 2>&1
$PY -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu > /dev/null 2>&1
( cd pkg && $PY -m pip install . 2>&1 | tail -1 )
echo "cpu: $(lscpu | grep -m1 'Model name' | sed 's/.*: *//'), $(nproc) threads, $(free -g | awk '/Mem/ {print $2}') GB RAM; torch $($PY -c 'import torch; print(torch.__version__)')"
$PY kv_tokens.py Qwen/Qwen2.5-0.5B-Instruct 8192 64 2>&1 | grep -v "Warning\|warn(\|^ *$"
$PY kv_tokens.py HuggingFaceTB/SmolLM2-360M 8192 0 2>&1 | grep -v "Warning\|warn(\|^ *$" | grep -v "### (2)"
echo "ALL DONE"
