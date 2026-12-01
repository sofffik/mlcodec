#!/usr/bin/env bash
# One GPU type: get a machine, smoke-test, run colab_cgpu.py, download results + samples, ALWAYS stop the machine.
# usage: gpu_job.sh <session name> <gpu: T4 | L4 | A100>      (runs detached; hard time limit 3 h)
C=/c/tmp/colabcli-venv/Scripts/colab.exe; export PYTHONIOENCODING=utf-8 PYTHONUTF8=1 MSYS_NO_PATHCONV=1 NO_COLOR=1
S=$1; GPU=$2; H=C:/tmp/ckpt-pub/fork/replay; L=/c/tmp/ckpt-pub/fork/replay/gpujob_$S.log; DEST=C:/tmp/ckpt-pub/fork/replay/gpu_$S
log() { echo "$(date +%H:%M:%S) $*" >> $L; }
cleanup() { $C download -s $S /content/out/results.txt "$DEST/results.txt" >> $L 2>&1; $C stop -s $S >> $L 2>&1; log "machine $S stopped (cleanup)"; }
START=$(date +%s); mkdir -p /c/tmp/ckpt-pub/fork/replay/gpu_$S; log "start $S $GPU"
for i in $(seq 1 24); do
  out=$($C new -s $S --gpu $GPU 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | tail -1); log "try $i: $out"
  case "$out" in *READY*) break;; esac; sleep 300
done
case "$out" in *READY*) ;; *) log "no $GPU machine in 2 h - giving up"; exit 1;; esac
trap cleanup EXIT                                           # whatever happens below, the machine is stopped at the end
for f in colab_cgpu.py creplay/replay.c creplay/creplay.py; do $C upload -s $S "$H/$f" "/content/$(basename $f)" >> $L 2>&1; done
cat > /c/tmp/ckpt-pub/fork/replay/_gpu_start.py <<'PY'
import os, subprocess, sys
os.makedirs("/content/cr", exist_ok=True)
for f in ("replay.c", "creplay.py"): os.replace("/content/" + f, "/content/cr/" + f)
r = subprocess.run([sys.executable, "/content/colab_cgpu.py", "/content/smoke", "/content/cr"], capture_output=True, text=True, env=dict(os.environ, SMOKE="1"), timeout=1500)
print("smoke rc", r.returncode, (r.stdout + r.stderr)[-700:].replace("\n", " | "))
if r.returncode == 0:
    subprocess.Popen("nohup sh -c \"%s /content/colab_cgpu.py /content/out /content/cr > /content/job.log 2>&1; echo ALLFINISHED >> /content/job.log\" > /dev/null 2>&1 &" % sys.executable, shell=True); print("full run started")
PY
$C exec -s $S --timeout 0 -f "$H/_gpu_start.py" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -a "smoke rc\|full run" >> $L
grep -q "full run started" $L || { log "smoke failed"; exit 1; }
while [ $(( $(date +%s) - START )) -lt 10800 ]; do
  sleep 120
  st=$(echo 'import os; l = open("/content/job.log").read() if os.path.exists("/content/job.log") else ""; print("STATE", "DONE" if "ALLFINISHED" in l else "RUNNING", len(l))' | $C exec -s $S 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -a STATE | tail -1); log "$st"
  case "$st" in *DONE*) break;; esac
done
for f in results.txt sample_step21.npz sample_step22.npz sample_step23.npz; do $C download -s $S /content/out/$f "$DEST/$f" >> $L 2>&1; done
$C download -s $S /content/job.log "$DEST/job.log" >> $L 2>&1
log "downloads done"
