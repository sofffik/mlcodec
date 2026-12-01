#!/usr/bin/env bash
# Builds llama.cpp with CUDA for this machine's card. Kept in its own file so no quoting can mangle it
# (an escaped quote inside the caller's single-quoted string broke this twice on 2026-11-30).
set -x
export PATH=/usr/local/cuda/bin:$PATH
ARCH=${1:-}
[ -n "$ARCH" ] || ARCH=$(python -c "import torch; c = torch.cuda.get_device_capability(0); print(c[0] * 10 + c[1])" 2>/dev/null)
[ -n "$ARCH" ] || ARCH=75
echo "building for CUDA architecture $ARCH"
cd /content || exit 1
rm -rf llama.cpp
git clone -q --depth 1 https://github.com/ggml-org/llama.cpp || exit 1
cd llama.cpp || exit 1
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$ARCH" -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release > /content/jobs/cmake.log 2>&1 || { tail -20 /content/jobs/cmake.log; exit 1; }
cmake --build build -j8 --target llama-bench llama-perplexity llama-quantize >> /content/jobs/cmake.log 2>&1 || { tail -20 /content/jobs/cmake.log; exit 1; }
pip install -q /content/llama.cpp/gguf-py >> /content/jobs/cmake.log 2>&1
ls -la build/bin/llama-bench build/bin/llama-perplexity build/bin/llama-quantize
