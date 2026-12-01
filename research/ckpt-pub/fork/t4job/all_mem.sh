#!/usr/bin/env bash
# Item 2 on its own machine: host memory used by SAVING a training checkpoint whose state lives on the GPU, at ~6 GB
# (500 M parameters: weights + two AdamW moments, float32). Scenarios: torch.save, mlcodec without a reference, the
# writer with the reference in memory, the writer with the reference on local disk, and the previous file read back.
# The same with the state in host memory (DEV=cpu) as the baseline measured before. Runs on the machine by itself.
cd /content; mkdir -p jobs out work; exec >> /content/jobs/all.log 2>&1
if ! mkdir /content/jobs/.lock 2>/dev/null; then echo "$(date) another all_mem.sh is already running - leaving it alone"; exit 0; fi
trap 'rmdir /content/jobs/.lock 2>/dev/null' EXIT
set -x; date
step() {
  n=$1; lim=$2; cmd=$3
  [ -f jobs/$n.ok ] && { echo "skip $n"; return 0; }
  rm -f jobs/$n.failed
  echo "=== $n"
  if timeout $lim bash -c "$cmd"; then touch jobs/$n.ok; else echo "FAILED $n"; touch jobs/$n.failed; return 1; fi
}
step setup 1200 'mkdir -p pkg && tar -xzf mlcodec_src.tar.gz -C pkg && pip install -q psutil ./pkg && python -c "import mlcodec, psutil; print(mlcodec.__version__)"' || exit 1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; command -v free > /dev/null && free -g | head -2
for dev in cuda cpu; do
  for sc in plain single writer writerdisk fromfile; do
    step "mem_${dev}_${sc}" 1800 "rm -f /content/work/*; DEV=$dev python /content/checkpoint_memory.py $sc 500 /content/pkg /content/work > /content/out/one.txt 2>&1; rc=\$?; echo \"### DEV=$dev\" >> /content/out/mem_results.txt; cat /content/out/one.txt >> /content/out/mem_results.txt; exit \$rc"
  done
done
rm -rf /content/work
step item1 7200 "python /content/delta_scratch.py /content/out 500 100"
touch jobs/ALLDONE; date; echo ALLFINISHED
