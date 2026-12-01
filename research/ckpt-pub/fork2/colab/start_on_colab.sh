#!/usr/bin/env bash
# Waits for a free Colab slot (never stops anyone else's machine), takes the best card it can get, uploads the
# experiment and starts it in the background on the machine. Writes progress to start.log next to this script.
export MSYS_NO_PATHCONV=1 PYTHONUTF8=1 NO_COLOR=1
C=/c/tmp/colabcli-venv/Scripts/colab.exe; HERE=/c/tmp/ckpt-pub/fork2/colab; LOG=$HERE/start.log
strip() { sed 's/\x1b\[[0-9;]*m//g'; }
echo "$(date +%H:%M) waiting for a free slot" >> $LOG
for i in $(seq 1 72); do                                  # up to 6 hours, one try every 5 minutes
  for g in A100 L4 T4; do
    timeout 280 $C new -s lossy --gpu $g 2>&1 | strip | tail -2 >> $LOG
    if timeout 60 $C sessions 2>&1 | strip | grep -q "^\[lossy\]"; then
      echo "$(date +%H:%M) got $g" >> $LOG
      timeout 120 $C upload -s lossy C:/tmp/ckpt-pub/fork2/colab/lossy_gpu.py /content/lossy_gpu.py 2>&1 | strip | tail -1 >> $LOG
      timeout 120 $C upload -s lossy C:/tmp/ckpt-pub/fork2/colab/launch.py /content/launch.py 2>&1 | strip | tail -1 >> $LOG
      timeout 120 $C exec -s lossy -f C:/tmp/ckpt-pub/fork2/colab/launch.py --timeout 60 2>&1 | strip | tail -3 >> $LOG
      echo "$(date +%H:%M) started" >> $LOG; exit 0
    fi
  done
  sleep 300
done
echo "$(date +%H:%M) gave up after 6 hours" >> $LOG
