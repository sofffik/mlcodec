import os, subprocess, sys, shutil
shutil.rmtree("/content/pkg_main", ignore_errors=True); os.makedirs("/content/pkg_main")
subprocess.run(["tar", "-xzf", "/content/mlcodec_src_main.tar.gz", "-C", "/content/pkg_main"], check=True)
r = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "/content/pkg_main", "psutil", "huggingface_hub"], capture_output=True, text=True); print(r.stderr[-400:])
r = subprocess.run([sys.executable, "-c", "import mlcodec, torch; print('mlcodec', mlcodec.__version__, 'torch', torch.__version__, torch.cuda.get_device_name(0))"], capture_output=True, text=True); print(r.stdout, r.stderr[-300:])
subprocess.Popen("cd /content && nohup %s /content/gpu_card.py > /content/card.log 2>&1 &" % sys.executable, shell=True); print("started in the background")
