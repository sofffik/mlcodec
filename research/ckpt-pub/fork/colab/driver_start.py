import os, subprocess, sys, shutil
shutil.rmtree("/content/pkg", ignore_errors=True); os.makedirs("/content/pkg"); os.makedirs("/content/w", exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/mlcodec_src.tar.gz", "-C", "/content/pkg"], check=True)
r = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "/content/pkg", "psutil"], capture_output=True, text=True); print(r.stderr[-300:])
import mlcodec; print("mlcodec", mlcodec.__version__, "installed")
subprocess.Popen("nohup %s /content/driver_run.py > /content/driver.log 2>&1 &" % sys.executable, shell=True); print("driver started in the background on the machine")
