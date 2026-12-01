import os, subprocess, sys
os.makedirs("/content/cr", exist_ok=True)
for f in ("replay.c", "creplay.py"): os.replace("/content/" + f, "/content/cr/" + f)
r = subprocess.run([sys.executable, "/content/colab_cgpu.py", "/content/smoke", "/content/cr"], capture_output=True, text=True, env=dict(os.environ, SMOKE="1"), timeout=1500)
print("smoke rc", r.returncode, (r.stdout + r.stderr)[-700:].replace("\n", " | "))
if r.returncode == 0:
    subprocess.Popen("nohup sh -c \"%s /content/colab_cgpu.py /content/out /content/cr > /content/job.log 2>&1; echo ALLFINISHED >> /content/job.log\" > /dev/null 2>&1 &" % sys.executable, shell=True); print("full run started")
