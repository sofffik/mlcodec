#!/usr/bin/env bash
# Queue: wait for a free Colab slot, run colab_optims.py on a T4 (high RAM), bring the results home, release the machine.
C=/c/tmp/colabcli-venv/Scripts/colab.exe; export PYTHONIOENCODING=utf-8 PYTHONUTF8=1 MSYS_NO_PATHCONV=1 NO_COLOR=1
H=C:/tmp/ckpt-pub/fork/replay; S=optims; log() { echo "$(date +%H:%M:%S) $*"; }
if $C sessions 2>&1 | grep -qF "[$S]"; then out="READY (already running)"; log "machine $S already running - reused"; else
for i in $(seq 1 36); do                                   # up to 3 hours, one try every 5 minutes
  out=$($C new -s $S --gpu T4 --high-mem 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | tail -2); log "try $i: $(echo "$out" | tr '\n' ' ' | cut -c1-160)"
  case "$out" in *READY*) break;; esac; sleep 300
done
fi
case "$out" in *READY*) ;; *) log "no free machine in 3 hours - giving up"; exit 1;; esac
$C upload -s $S "$H/mlcodec_src.tar.gz" /content/mlcodec_src.tar.gz | tail -1; $C upload -s $S "$H/colab_optims.py" /content/colab_optims.py | tail -1
cat > "$H/_start_optims.py" <<'EOF'
import os, subprocess, sys, shutil
shutil.rmtree("/content/pkg", ignore_errors=True); os.makedirs("/content/pkg")
subprocess.run(["tar", "-xzf", "/content/mlcodec_src.tar.gz", "-C", "/content/pkg"], check=True)
r = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "/content/pkg"], capture_output=True, text=True); print(r.stderr[-300:])
import mlcodec; print("mlcodec", mlcodec.__version__)
subprocess.Popen("nohup %s /content/colab_optims.py /content/w > /content/optims.log 2>&1 &" % sys.executable, shell=True); print("started")
EOF
$C exec -s $S --timeout 600 -f "$H/_start_optims.py" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | tail -3
for i in $(seq 1 60); do                                   # up to 2 hours of running
  sleep 120
  st=$(echo 'import os; l = open("/content/optims.log").read(); print("STATE", "DONE" if "DONE optimizers" in l else ("ERROR" if "Traceback" in l else "RUNNING"), len(l))' | $C exec -s $S 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -a STATE | tail -1)
  log "$st"; case "$st" in *DONE*|*ERROR*) break;; esac
done
$C download -s $S /content/w/optims_results.txt "$H/optims_results_t4.txt" 2>&1 | tail -1
$C download -s $S /content/optims.log "$H/optims_t4.log" 2>&1 | tail -1
[ -s "$H/optims_t4.log" ] && { $C stop -s $S 2>&1 | tail -1; log "machine released"; } || log "download failed - machine left running for inspection"
cat "$H/optims_results_t4.txt" 2>/dev/null
