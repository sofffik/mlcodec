#!/usr/bin/env bash
export MSYS_NO_PATHCONV=1 PYTHONUTF8=1 NO_COLOR=1
C=/c/tmp/colabcli-venv/Scripts/colab.exe; L=/c/tmp/ckpt-pub/fork2/colab/out4
for i in $(seq 1 30); do
  for f in log.txt results.jsonl summary_scratch_mom.txt; do timeout 90 $C download -s lossy /content/out4/$f C:/tmp/ckpt-pub/fork2/colab/out4/$f > /dev/null 2>&1; done
  timeout 90 $C download -s lossy /content/out4_run.log C:/tmp/ckpt-pub/fork2/colab/out4/run.log > /dev/null 2>&1
  grep -q '==== all done' $L/log.txt 2>/dev/null && { echo "$(date +%H:%M) done" >> $L/poll.log; exit 0; }
  echo "$(date +%H:%M) $(grep -c '' $L/results.jsonl 2>/dev/null) runs saved" >> $L/poll.log
  sleep 300
done
