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
