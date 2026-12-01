#!/usr/bin/env bash
export MSYS_NO_PATHCONV=1 PYTHONUTF8=1 NO_COLOR=1
C=/c/tmp/colabcli-venv/Scripts/colab.exe; D=C:/tmp/ckpt-pub/fork2/colab/side; L=/c/tmp/ckpt-pub/fork2/colab/side
for i in $(seq 1 90); do
  for f in /content/bench_out/bench.jsonl /content/out/m_size.txt /content/jobs/mx.log /content/jobs/bench.log /content/jobs/done_side.txt /content/bench_out_gpu_before.txt; do
    timeout 90 $C download -s fork2 $f $D/$(basename $f) > /dev/null 2>&1; done
  n=$(grep -c . $L/bench.jsonl 2>/dev/null); echo "$(date +%H:%M) bench lines ${n:-0}; side done: $(tr '\n' ' ' < $L/done_side.txt 2>/dev/null)"
  grep -q bench_done $L/done_side.txt 2>/dev/null && grep -q mx_done $L/done_side.txt 2>/dev/null && { echo "both side jobs done"; exit 0; }
  sleep 120
done
