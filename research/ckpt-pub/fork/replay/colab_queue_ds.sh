#!/usr/bin/env bash
# Queue item: DeepSpeed / Transformer Engine FusedAdam. Waits for the running replay+optimizers job to finish first.
C=/c/tmp/colabcli-venv/Scripts/colab.exe; export PYTHONIOENCODING=utf-8 PYTHONUTF8=1 MSYS_NO_PATHCONV=1 NO_COLOR=1
H=C:/tmp/ckpt-pub/fork/replay; S=dsfused; log() { echo "$(date +%H:%M:%S) $*"; }
for i in $(seq 1 120); do [ -s /c/tmp/ckpt-pub/fork/replay/full_optims.log ] && break; sleep 60; done
log "previous job finished (or waited 2 h); starting"
for i in $(seq 1 24); do
  out=$($C new -s $S --gpu T4 --high-mem 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | tail -1); log "try $i: $out"
  case "$out" in *READY*) break;; esac; sleep 300
done
case "$out" in *READY*) ;; *) log "no machine"; exit 1;; esac
for f in mlcodec_src.tar.gz colab_replay.py; do $C upload -s $S "$H/$f" /content/$f 2>&1 | tail -1 | cut -c1-120; done
cat > /c/tmp/ckpt-pub/fork/replay/_start_ds.py <<'PY'
import os, subprocess, sys, shutil
shutil.rmtree("/content/pkg", ignore_errors=True); os.makedirs("/content/pkg")
subprocess.run(["tar", "-xzf", "/content/mlcodec_src.tar.gz", "-C", "/content/pkg"], check=True)
for pkg in (["/content/pkg"], ["deepspeed"], ["--no-build-isolation", "transformer_engine[pytorch]"]):
    r = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet"] + pkg, capture_output=True, text=True, timeout=1800); print(pkg[-1], "install rc", r.returncode, r.stderr[-200:].replace("\n", " "))
V = []
for v, mod in (("ds_fused_fp32g", "from deepspeed.ops.adam import FusedAdam; import torch; FusedAdam([torch.nn.Parameter(torch.zeros(4, device='cuda'))])"), ("te_fused_fp32g", "from transformer_engine.pytorch.optimizers import FusedAdam")):
    r = subprocess.run([sys.executable, "-c", mod], capture_output=True, text=True, timeout=1800); print(v, "usable:", r.returncode == 0, r.stderr[-200:].replace("\n", " "))
    if r.returncode == 0: V.append(v)
V.append("adamw_fused_fp32g")                         # torch fused, same machine, as the reference row
r = subprocess.run([sys.executable, "/content/colab_replay.py", "/content/smoke", "", ",".join(V)], capture_output=True, text=True, env=dict(os.environ, SMOKE="1"), timeout=2400)
print("smoke rc", r.returncode, (r.stdout + r.stderr)[-500:].replace("\n", " | "))
if r.returncode == 0:
    subprocess.Popen("nohup sh -c \"%s /content/colab_replay.py /content/w '' %s > /content/ds.log 2>&1; echo ALLFINISHED >> /content/ds.log\" > /dev/null 2>&1 &" % (sys.executable, ",".join(V)), shell=True); print("full run started:", V)
PY
$C exec -s $S --timeout 0 -f "$H/_start_ds.py" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -a "install rc\|usable\|smoke rc\|full run" | cut -c1-400
for i in $(seq 1 60); do
  sleep 120
  st=$(echo 'import os; l = open("/content/ds.log").read() if os.path.exists("/content/ds.log") else "NOLOG"; print("STATE", "DONE" if "ALLFINISHED" in l or l == "NOLOG" else "RUNNING", len(l))' | $C exec -s $S 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -a STATE | tail -1); log "$st"
  case "$st" in *DONE*) break;; esac
done
$C download -s $S /content/w/replay_results.txt "$H/ds_results.txt" 2>&1 | tail -1 | cut -c1-120; $C download -s $S /content/ds.log "$H/ds.log" 2>&1 | tail -1 | cut -c1-120
$C stop -s $S 2>&1 | tail -1; log "machine released"
cat /c/tmp/ckpt-pub/fork/replay/ds_results.txt 2>/dev/null
