import os, subprocess, sys, shutil
shutil.rmtree("/content/pkg", ignore_errors=True); os.makedirs("/content/pkg"); os.makedirs("/content/w", exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/mlcodec_src.tar.gz", "-C", "/content/pkg"], check=True)
r = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "/content/pkg", "psutil"], capture_output=True, text=True); print(r.stdout[-200:], r.stderr[-300:])
import importlib, mlcodec; print("mlcodec", mlcodec.__version__, "installed")
r = subprocess.run([sys.executable, "/content/memtest.py", "writer", "8", "/content/w", "cuda"], capture_output=True, text=True); print(r.stdout[-700:], r.stderr[-300:])
