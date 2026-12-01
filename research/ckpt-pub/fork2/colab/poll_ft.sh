#!/usr/bin/env bash
# Every 5 minutes: copy the 7B home-card test's log and results to the laptop. Ends when its run said "all done".
export MSYS_NO_PATHCONV=1 PYTHONUTF8=1 NO_COLOR=1
C=/c/tmp/colabcli-venv/Scripts/colab.exe; D=C:/tmp/ckpt-pub/fork2/colab/ft7b; L=/c/tmp/ckpt-pub/fork2/colab/ft7b; mkdir -p $L
for i in $(seq 1 84); do
  for f in log.txt results.jsonl; do timeout 90 $C download -s lossy /content/ft_out/$f $D/$f > /dev/null 2>&1; done
  timeout 90 $C download -s lossy /content/ft_7b.log $D/ft_7b.log > /dev/null 2>&1
  grep -q '==== all done' $L/log.txt 2>/dev/null && { echo "$(date +%H:%M) done" >> $L/poll.log; exit 0; }
  echo "$(date +%H:%M) $(grep -c '' $L/results.jsonl 2>/dev/null) runs saved" >> $L/poll.log
  sleep 300
done
