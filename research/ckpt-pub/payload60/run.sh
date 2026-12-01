#!/usr/bin/env bash
# round 60: how far the GGUF storage idea goes. (a) predict the block law from the reference too; (b) chained
# references (Q4 against Q6, not only against Q8); (c) can a published quant be reproduced from the repo's own F16
# with llama-quantize (CPU build, no CUDA)? Linux x86 only.
cd "$(dirname "$0")"
S="$(uname -s)-$(uname -m)"; echo "system: $S"
[ "$S" = "Linux-x86_64" ] || { echo "not needed on this system"; exit 0; }
sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc /opt/hostedtoolcache/CodeQL > /dev/null 2>&1; df -h / | tail -1
python3 -m venv env && . env/bin/activate; PY=python
$PY -m pip install --quiet "numpy<2" huggingface_hub gguf > /dev/null 2>&1
echo "cpu: $(lscpu | grep -m1 'Model name' | sed 's/.*: *//'), $(nproc) threads, $(free -g | awk '/Mem/ {print $2}') GB RAM"
echo "building llama.cpp (CPU only, for llama-quantize)"
( cd /tmp && rm -rf llama.cpp && git clone -q --depth 1 https://github.com/ggml-org/llama.cpp && cd llama.cpp \
  && cmake -B build -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release > /tmp/cmake.log 2>&1 \
  && cmake --build build -j4 --target llama-quantize >> /tmp/cmake.log 2>&1 && echo "llama.cpp $(git rev-parse --short HEAD) built" ) || { echo "BUILD FAILED"; tail -5 /tmp/cmake.log; }
$PY repo_store.py "Qwen/Qwen2.5-0.5B-Instruct-GGUF:q8_0.gguf,q6_k.gguf,q5_k_m.gguf,q4_k_m.gguf" --f16 fp16.gguf --quant Q4_K_M,Q6_K,Q8_0 2>&1 | grep -v "Warning\|warn("
$PY repo_store.py "bartowski/Llama-3.2-1B-Instruct-GGUF:Q8_0.gguf,Q6_K.gguf,Q4_K_M.gguf" --f16 f16.gguf --quant Q4_K_M,Q6_K 2>&1 | grep -v "Warning\|warn("
echo "ALL DONE"
