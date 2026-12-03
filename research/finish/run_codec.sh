#!/usr/bin/env bash
# free public 4-core runner, jobs of the "finish" branch. Nothing sensitive may go to the job log: the workflow sends stdout into the encrypted result.
MODE=$1; ID=$2; cd "$(dirname "$0")"; W=$PWD
sudo mkdir -p /mnt/work && sudo chown "$USER" /mnt/work; export WORK=/mnt/work
echo "mode $MODE job $ID | $(date -u +%FT%TZ) | $(nproc) cpus | $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) | $(python -V) | free GB: / $(df -BG --output=avail / | tail -1) /mnt $(df -BG --output=avail /mnt | tail -1)"
python -m pip install -q numpy zstandard psutil gguf huggingface_hub > pip.log 2>&1 || tail -3 pip.log
mkdir -p pkg && tar -xzf mlcodec_src.tar.gz -C pkg && python -m pip install -q ./pkg > pip2.log 2>&1 || tail -5 pip2.log
python -c "import mlcodec, mlcodec.ints as i; print('mlcodec', mlcodec.__version__, 'integer coder', i.available())"
if [ "$MODE" = "gp" ]; then
  python -m pip install -q ggufpacker > pip3.log 2>&1 || tail -5 pip3.log
  echo "$(ggufpacker --version 2>&1 | head -1) | $(python -m pip show ggufpacker 2>/dev/null | grep -i '^license\|^version' | tr '\n' ' ')"
  python gp_job.py "$ID" 2>&1 | grep -v Warn | cut -c1-700 | tail -400
elif [ "$MODE" = "tests" ]; then
  for t in pkg/tests/test_*.py; do printf '%s: ' "$(basename "$t")"; python "$t" > t.log 2>&1; echo "exit $? | $(tail -1 t.log | cut -c1-160)"; done
fi
echo "FILES: $(ls *.txt *.jsonl 2>/dev/null | tr '\n' ' ')"
