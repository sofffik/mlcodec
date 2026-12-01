import os, subprocess, sys, shutil
shutil.rmtree("/content/pkg", ignore_errors=True); os.makedirs("/content/pkg")
subprocess.run(["tar", "-xzf", "/content/mlcodec_src.tar.gz", "-C", "/content/pkg"], check=True)
r = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "/content/pkg"], capture_output=True, text=True); print(r.stderr[-300:])
import mlcodec; print("mlcodec", mlcodec.__version__)
subprocess.Popen("nohup %s /content/colab_replay.py /content/w '' > /content/replay.log 2>&1 &" % sys.executable, shell=True); print("started")
