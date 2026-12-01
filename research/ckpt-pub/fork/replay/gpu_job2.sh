#!/usr/bin/env bash
# T4 (high RAM): (1) Pythia-160m fused AdamW with Colab's torch, (2) small GPT with Colab's torch, (3) the same small GPT
# with torch 2.5.1 (the laptop's version) on the same card. Downloads everything and ALWAYS stops the machine.
C=/c/tmp/colabcli-venv/Scripts/colab.exe; export PYTHONIOENCODING=utf-8 PYTHONUTF8=1 MSYS_NO_PATHCONV=1 NO_COLOR=1
S=${1:-cgpu_t4}; GPU=${2:-T4}; MEM=${3:---high-mem}; H=C:/tmp/ckpt-pub/fork/replay; L=/c/tmp/ckpt-pub/fork/replay/gpujob2_$S.log; DEST=C:/tmp/ckpt-pub/fork/replay/gpu2_$S
log() { echo "$(date +%H:%M:%S) $*" >> $L; }
cleanup() { $C download -s $S /content/out/results.txt "$DEST/results.txt" >> $L 2>&1; $C stop -s $S >> $L 2>&1; log "machine $S stopped (cleanup)"; }
START=$(date +%s); mkdir -p /c/tmp/ckpt-pub/fork/replay/gpu2_$S; log "start $S $GPU $MEM"
for i in $(seq 1 24); do
  out=$($C new -s $S --gpu $GPU $MEM 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | tail -1); log "try $i: $out"
  case "$out" in *READY*) break;; esac; sleep 300
done
case "$out" in *READY*) ;; *) log "no $GPU machine in 2 h - giving up"; exit 1;; esac
trap cleanup EXIT
for f in colab_cgpu.py cmp_capture.py train_capture2.py creplay/replay.c creplay/creplay.py; do $C upload -s $S "$H/$f" "/content/$(basename $f)" >> $L 2>&1; done
cat > /c/tmp/ckpt-pub/fork/replay/_gpu2_start.py <<'PY'
import os, subprocess, sys
os.makedirs("/content/cr", exist_ok=True)
for f in ("replay.c", "creplay.py"): os.replace("/content/" + f, "/content/cr/" + f)
job = r'''set -x
PY=%s
mkdir -p /content/out
$PY /content/colab_cgpu.py /content/out /content/cr
OPTKIND=fused $PY /content/train_capture2.py /content/cap214 30 2 && $PY /content/cmp_capture.py /content/cap214 /content/cr /content/out small_torch214 >> /content/out/results.txt 2>&1
rm -rf /content/cap214
pip install --quiet --target /content/t25 "torch==2.5.1" --index-url https://download.pytorch.org/whl/cu121 > /content/t25.log 2>&1
PYTHONPATH=/content/t25 OPTKIND=fused $PY /content/train_capture2.py /content/cap251 30 2 && PYTHONPATH=/content/t25 $PY /content/cmp_capture.py /content/cap251 /content/cr /content/out small_torch251 >> /content/out/results.txt 2>&1
echo ALLFINISHED
''' % sys.executable
open("/content/job.sh", "w").write(job)
subprocess.Popen("nohup bash /content/job.sh > /content/job.log 2>&1 &", shell=True); print("full run started")
PY
$C exec -s $S --timeout 0 -f "$H/_gpu2_start.py" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -a "full run" >> $L
grep -q "full run started" $L || { log "start failed"; exit 1; }
while [ $(( $(date +%s) - START )) -lt 10800 ]; do
  sleep 120
  st=$(echo 'import os; l = open("/content/job.log").read() if os.path.exists("/content/job.log") else ""; print("STATE", "DONE" if "ALLFINISHED" in l else "RUNNING", len(l))' | $C exec -s $S 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -a STATE | tail -1); log "$st"
  case "$st" in *DONE*) break;; esac
done
for f in $(echo 'import os; print(" ".join(sorted(os.listdir("/content/out"))))' | $C exec -s $S 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -a "npz\|txt" | tail -1); do $C download -s $S /content/out/$f "$DEST/$f" >> $L 2>&1; done
$C download -s $S /content/job.log "$DEST/job.log" >> $L 2>&1; $C download -s $S /content/t25.log "$DEST/t25.log" >> $L 2>&1
log "downloads done"
