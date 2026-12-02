#!/usr/bin/env bash
# GGUF repo mode, run 5: the predicted block law (conditioned on the file's own d), the new reference choice, the same
# 11 repos as run 3 (PREDICTION_gguf3.md). Reuses run 4's machine: its own markers live in jobs4, its results in out4.
cd /content; mkdir -p jobs4 out4 work; exec >> /content/jobs4/all.log 2>&1
if ! mkdir /content/jobs4/.lock 2>/dev/null; then echo "$(date) another all_gguf4.sh is already running - leaving it alone"; exit 0; fi
trap 'rmdir /content/jobs4/.lock 2>/dev/null' EXIT
set -x; date
step() {
  n=$1; lim=$2; cmd=$3
  [ -f jobs4/$n.ok ] && { echo "skip $n"; return 0; }
  rm -f jobs4/$n.failed
  echo "=== $n"
  if timeout $lim bash -c "$cmd"; then touch jobs4/$n.ok; else echo "FAILED $n"; touch jobs4/$n.failed; return 1; fi
}
step setup 1200 'rm -rf pkg4 && mkdir -p pkg4 && tar -xzf mlcodec_src_gguf4.tar.gz -C pkg4 && pip install -q --force-reinstall --no-deps ./pkg4 && pip install -q zstandard psutil gguf huggingface_hub lz4 && { test -f gear || cc -O2 -o gear gear.c; } && { test -s gear_table.txt || { curl -sL --fail https://raw.githubusercontent.com/srijs/rust-gearhash/adad44e7141cfd29d898cf6e0858f50b995db286/src/table.rs | grep -o "0x[0-9a-fA-F]\{16\}" | sed s/0x// > gear_table.txt; }; } && test $(wc -l < gear_table.txt) -eq 256 && python pkg4/tests/test_ggufq_c.py && python pkg4/tests/test_gguf_law.py && python -c "import mlcodec, zstandard, psutil; print(mlcodec.__version__)"' || exit 1
step gguf4 16000 'python /content/gguf_bench2.py /content/out4 10 unsloth/Qwen3.5-0.8B-GGUF'
touch jobs4/ALLDONE; date; echo ALLFINISHED
