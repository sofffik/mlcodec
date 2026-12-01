#!/usr/bin/env bash
# keeps asking Colab for a large card; when one is assigned, uploads the package and the script and starts the 7B run there
export MSYS_NO_PATHCONV=1; C=/c/tmp/colabcli-venv/Scripts/colab.exe; D=C:/tmp/ckpt-pub/colab
for i in $(seq 1 20); do
  for opt in "--gpu A100" "--gpu L4" "--gpu T4 --high-mem"; do
    timeout 300 $C new -s big2 $opt > /dev/null 2>&1
    if $C sessions 2>&1 | grep -q "^\[big2\]"; then echo "assigned: $opt (try $i, $(date +%H:%M))"; break 2; fi
  done
  echo "try $i at $(date +%H:%M): no large card"; sleep 150
done
$C sessions 2>&1 | grep -q "^\[big2\]" || { echo "GAVE UP"; exit 1; }
$C sessions 2>&1 | grep "^\[big2\]"
timeout 300 $C upload -s big2 $D/mlcodec_src.tar.gz /content/mlcodec_src.tar.gz 2>&1 | tail -1
timeout 300 $C upload -s big2 $D/gpu_card2.py /content/gpu_card2.py 2>&1 | tail -1
timeout 400 $C exec -s big2 -f $D/setup_big2.py --timeout 300 2>&1 | tail -4
echo "STARTED $(date +%H:%M)"
