#!/usr/bin/env bash
# Everything runs ON the Colab machine: package install, llama.cpp build, smoke arms, then the full comparison.
# Nothing here needs the laptop; the laptop only downloads results. Each step is skipped when its .ok marker exists,
# so this script can be started again at any time (new machine, or the same one) and continues where it stopped.
cd /content; mkdir -p jobs out smoke; exec >> /content/jobs/all.log 2>&1
# only one copy may run: a second one would delete the build directory under the first (it did, on 2026-11-30)
# a lock that does not depend on flock being installed: mkdir is atomic everywhere, and a lock older than
# 6 h is stale (the holder died), so a later run can take it over
if ! mkdir /content/jobs/.lock 2>/dev/null; then
  if [ -n "$(find /content/jobs/.lock -maxdepth 0 -mmin +360 2>/dev/null)" ]; then
    echo "$(date) taking over a lock older than 6 h"; rmdir /content/jobs/.lock 2>/dev/null; mkdir /content/jobs/.lock 2>/dev/null || { echo "could not take the lock"; exit 0; }
  else
    echo "$(date) another all.sh is already running - leaving it alone"; exit 0
  fi
fi
trap 'rmdir /content/jobs/.lock 2>/dev/null' EXIT
set -x; date
step() {
  n=$1; lim=$2; cmd=$3
  [ -f jobs/$n.ok ] && { echo "skip $n"; return 0; }
  rm -f jobs/$n.failed                                     # a stale marker must not look like this run failing
  echo "=== $n"
  if timeout $lim bash -c "$cmd"; then touch jobs/$n.ok; else echo "FAILED $n"; touch jobs/$n.failed; return 1; fi
}
MD05=$(python -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen2.5-0.5B', allow_patterns=['*.safetensors','*.json','merges.txt','vocab.json'], cache_dir='/content/hf'))")
MD7=$(python -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen2.5-7B', allow_patterns=['*.safetensors','*.json','merges.txt','vocab.json'], cache_dir='/content/hf'))")
echo "model dirs: $MD05 | $MD7"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
step setup 1200 'mkdir -p pkg && tar -xzf mlcodec_src.tar.gz -C pkg && pip install -q ./pkg && python -c "from mlcodec import replay; print(chr(109)+chr(108)+chr(114), replay._L().mlr_version())"' || exit 1
step versions_test 1200 'cd /content/pkg && (ls mlcodec/_lib/*.so > /dev/null 2>&1 || python build_lib.py) && python tests/test_versions.py'
step versions_bench 3600 'python /content/versions_bench.py /content/out'
step build 4800 'bash /content/build.sh' || exit 1
step smoke_ours 1800 'SMOKE=1 python /content/ours_gen.py /content/smoke'
step smoke_llama 2400 "SMOKE=1 python /content/llama_arms.py /content/smoke $MD05 /content/smoke/wiki.test.raw; rm -rf /content/gguf"
step ours 7200 'python /content/ours_gen.py /content/out'
step llama 10800 "python /content/llama_arms.py /content/out $MD7 /content/out/wiki.test.raw"
touch jobs/ALLDONE; date; echo ALLFINISHED
