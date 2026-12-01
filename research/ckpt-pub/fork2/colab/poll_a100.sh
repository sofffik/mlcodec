#!/usr/bin/env bash
# Every 5 minutes: copy the A100 run's log, results and summaries to the laptop. Ends when both runs said "all done".
export MSYS_NO_PATHCONV=1 PYTHONUTF8=1 NO_COLOR=1
C=/c/tmp/colabcli-venv/Scripts/colab.exe; D=C:/tmp/ckpt-pub/fork2/colab/a100; L=/c/tmp/ckpt-pub/fork2/colab/a100
for i in $(seq 1 60); do
  for f in log.txt results.jsonl summary_scratch.txt summary_finetune.txt summary_scratch_ablation.txt run.log run2.log; do
    timeout 90 $C download -s lossy /content/out/$f $D/$f > /dev/null 2>&1
  done
  [ "$(grep -c '==== all done' $L/log.txt 2>/dev/null)" -ge 2 ] && { echo "$(date +%H:%M) both runs done" >> $L/poll.log; exit 0; }
  echo "$(date +%H:%M) $(grep -c '' $L/results.jsonl 2>/dev/null) runs saved" >> $L/poll.log
  sleep 300
done
