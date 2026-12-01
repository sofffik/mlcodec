#!/usr/bin/env bash
export MSYS_NO_PATHCONV=1 PYTHONUTF8=1 NO_COLOR=1
C=/c/tmp/colabcli-venv/Scripts/colab.exe; L=/c/tmp/ckpt-pub/fork2/colab/moe_res
for i in $(seq 1 30); do
  for f in /content/moe_out/results.jsonl /content/moe_out/log.txt /content/jobs/moe_a100.log /content/jobs/done_side.txt; do timeout 90 $C download -s fork2 $f C:/tmp/ckpt-pub/fork2/colab/moe_res/$(basename $f) > /dev/null 2>&1; done
  echo "$(date +%H:%M) MoE runs saved: $(grep -c . $L/results.jsonl 2>/dev/null)"
  grep -q moe_all_done $L/done_side.txt 2>/dev/null && { echo "MoE all done"; exit 0; }
  sleep 180
done
