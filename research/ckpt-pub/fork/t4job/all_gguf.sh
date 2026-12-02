#!/usr/bin/env bash
# GGUF repo mode v0 on real quantiser repos (PREDICTION_gguf.md).
cd /content; mkdir -p jobs out work; exec >> /content/jobs/all.log 2>&1
if ! mkdir /content/jobs/.lock 2>/dev/null; then echo "$(date) another all_gguf.sh is already running - leaving it alone"; exit 0; fi
trap 'rmdir /content/jobs/.lock 2>/dev/null' EXIT
set -x; date
step() {
  n=$1; lim=$2; cmd=$3
  [ -f jobs/$n.ok ] && { echo "skip $n"; return 0; }
  rm -f jobs/$n.failed
  echo "=== $n"
  if timeout $lim bash -c "$cmd"; then touch jobs/$n.ok; else echo "FAILED $n"; touch jobs/$n.failed; return 1; fi
}
step setup 1200 'mkdir -p pkg && tar -xzf mlcodec_src_gguf.tar.gz -C pkg && pip install -q zstandard psutil gguf huggingface_hub ./pkg && python -c "import mlcodec, zstandard, psutil; print(mlcodec.__version__)"' || exit 1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
step gguf 12000 'python /content/gguf_bench.py /content/out Qwen/Qwen2.5-0.5B-Instruct-GGUF bartowski/Llama-3.2-1B-Instruct-GGUF'
touch jobs/ALLDONE; date; echo ALLFINISHED
