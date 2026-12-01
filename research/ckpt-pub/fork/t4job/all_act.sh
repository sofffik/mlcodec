#!/usr/bin/env bash
# Activations (lossless compression per tensor type: Qwen2.5-7B SiLU or 3B on a small card, Phi-2 GELU), then the two
# version-store checks that wait for the 64-bit kernel index: the > 2^31-value round trip and the Qwen2.5-3B bench.
# (The item-2 true peaks ran in the first version of this chain on 2026-11-30 and are in out_act/out__mem_peak.txt.)
# Runs on the machine by itself; the laptop only downloads the result files.
cd /content; mkdir -p jobs out work; exec >> /content/jobs/all.log 2>&1
if ! mkdir /content/jobs/.lock 2>/dev/null; then echo "$(date) another all_act.sh is already running - leaving it alone"; exit 0; fi
trap 'rmdir /content/jobs/.lock 2>/dev/null' EXIT
set -x; date
step() {
  n=$1; lim=$2; cmd=$3
  [ -f jobs/$n.ok ] && { echo "skip $n"; return 0; }
  rm -f jobs/$n.failed
  echo "=== $n"
  if timeout $lim bash -c "$cmd"; then touch jobs/$n.ok; else echo "FAILED $n"; touch jobs/$n.failed; return 1; fi
}
step setup 1200 'mkdir -p pkg && tar -xzf mlcodec_src_next.tar.gz -C pkg && pip install -q zstandard psutil ./pkg && python -c "import mlcodec, zstandard, psutil; print(mlcodec.__version__)"' || exit 1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
step act 9000 'python /content/act_bench.py /content/out'
step bigtest 1800 'cd /content/pkg && (ls mlcodec/_lib/*.so > /dev/null 2>&1 || python build_lib.py) && MLCODEC_BIG_TEST=1 python tests/test_versions.py > /content/out/bigtest.txt 2>&1; rc=$?; cat /content/out/bigtest.txt; exit $rc'
step versions_bench 3600 'python /content/versions_bench.py /content/out'
touch jobs/ALLDONE; date; echo ALLFINISHED
