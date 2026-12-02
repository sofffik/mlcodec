#!/usr/bin/env bash
# GGUF repo mode, C path, 11 repos, the same ones as run 3, with the predicted block law and the new reference choice (PREDICTION_gguf3.md).
cd /content; mkdir -p jobs out work; exec >> /content/jobs/all.log 2>&1
if ! mkdir /content/jobs/.lock 2>/dev/null; then echo "$(date) another all_gguf3.sh is already running - leaving it alone"; exit 0; fi
trap 'rmdir /content/jobs/.lock 2>/dev/null' EXIT
set -x; date
step() {
  n=$1; lim=$2; cmd=$3
  [ -f jobs/$n.ok ] && { echo "skip $n"; return 0; }
  rm -f jobs/$n.failed
  echo "=== $n"
  if timeout $lim bash -c "$cmd"; then touch jobs/$n.ok; else echo "FAILED $n"; touch jobs/$n.failed; return 1; fi
}
step setup 1200 'mkdir -p pkg && tar -xzf mlcodec_src_gguf3.tar.gz -C pkg && pip install -q zstandard psutil gguf huggingface_hub lz4 ./pkg && curl -sL --fail https://raw.githubusercontent.com/srijs/rust-gearhash/adad44e7141cfd29d898cf6e0858f50b995db286/src/table.rs | grep -o "0x[0-9a-fA-F]\{16\}" | sed s/0x// > gear_table.txt && test $(wc -l < gear_table.txt) -eq 256 && cc -O2 -o gear gear.c && python pkg/tests/test_ggufq_c.py && python -c "import mlcodec, zstandard, psutil; print(mlcodec.__version__)"' || exit 1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
step gguf3 16000 'python /content/gguf_bench2.py /content/out 10 unsloth/Qwen3.5-0.8B-GGUF'
touch jobs/ALLDONE; date; echo ALLFINISHED
