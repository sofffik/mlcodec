#!/usr/bin/env bash
# Where can lossless activation coding improve (PREDICTION_act2.md): channel, token and layer structure.
cd /content; mkdir -p jobs out work; exec >> /content/jobs/all.log 2>&1
if ! mkdir /content/jobs/.lock 2>/dev/null; then echo "$(date) another all_act2.sh is already running - leaving it alone"; exit 0; fi
trap 'rmdir /content/jobs/.lock 2>/dev/null' EXIT
set -x; date
step() {
  n=$1; lim=$2; cmd=$3
  [ -f jobs/$n.ok ] && { echo "skip $n"; return 0; }
  rm -f jobs/$n.failed
  echo "=== $n"
  if timeout $lim bash -c "$cmd"; then touch jobs/$n.ok; else echo "FAILED $n"; touch jobs/$n.failed; return 1; fi
}
step setup 1200 'mkdir -p pkg && tar -xzf mlcodec_src_whole.tar.gz -C pkg && pip install -q zstandard psutil datasets ./pkg && python -c "import mlcodec, zstandard, psutil; print(mlcodec.__version__)"' || exit 1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
step act2 7200 'python /content/act2_bench.py /content/out'
touch jobs/ALLDONE; date; echo ALLFINISHED
