#!/usr/bin/env bash
# round 63b: compare TENSOR BY TENSOR with a self-check (63 compared by file offset and was invalid).
# round 63: rebuild published GGUF quants from the repo's own F16 with the uploader's stated llama.cpp release (b3821)
# and his published importance matrix. CPU build only. Linux x86.
cd "$(dirname "$0")"
S="$(uname -s)-$(uname -m)"; echo "system: $S"
[ "$S" = "Linux-x86_64" ] || { echo "not needed on this system"; exit 0; }
python3 -m venv env && . env/bin/activate; PY=python
$PY -m pip install --quiet "numpy>=2" huggingface_hub gguf > /dev/null 2>&1
build() {   # $1 = release tag
  rm -rf /tmp/lc && git clone -q --depth 1 --branch "$1" https://github.com/ggml-org/llama.cpp /tmp/lc || return 1
  ( cd /tmp/lc && cmake -B build -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release > /tmp/cm.log 2>&1 && cmake --build build -j4 --target llama-quantize >> /tmp/cm.log 2>&1 ) || { tail -5 /tmp/cm.log; return 1; }
  ls /tmp/lc/build/bin/llama-quantize > /dev/null && echo "llama.cpp $1 built"
}
if build b3821; then
  $PY requant.py bartowski/Llama-3.2-1B-Instruct-GGUF f16.gguf Llama-3.2-1B-Instruct.imatrix "Q8_0:Q8_0.gguf,Q6_K:Q6_K.gguf,Q4_K_M:Q4_K_M.gguf" /tmp/lc/build/bin/llama-quantize 2>&1 | grep -v "Warning\|warn("
else echo "BUILD OF b3821 FAILED"; fi
echo "ALL DONE"
