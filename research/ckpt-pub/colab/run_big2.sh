#!/usr/bin/env bash
bash /c/tmp/ckpt-pub/colab/launch_big2.sh || exit 1
export MSYS_NO_PATHCONV=1; C=/c/tmp/colabcli-venv/Scripts/colab.exe; D=C:/tmp/ckpt-pub/colab
for i in $(seq 1 90); do
  sleep 60
  timeout 90 $C download -s big2 /content/card2_results.txt $D/card2_part2.txt > /dev/null 2>&1
  timeout 90 $C download -s big2 /content/card2.log $D/card2_part2.log > /dev/null 2>&1
  grep -q "ALL DONE" $D/card2_part2.txt 2>/dev/null && { echo DONE; break; }
  $C sessions 2>&1 | grep -q "^\[big2\]" || { echo "MACHINE GONE at $(date +%H:%M)"; break; }
done
grep -a "^  [A-Za-z]\|on the card:\|switch to\|==\|ALL DONE\|FAILED\|skipped" $D/card2_part2.txt | cut -c1-260
