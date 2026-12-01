import os, subprocess, sys, shutil
shutil.rmtree("/content/pkg", ignore_errors=True); os.makedirs("/content/pkg")
subprocess.run(["tar", "-xzf", "/content/mlcodec_src.tar.gz", "-C", "/content/pkg"], check=True)
r = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "/content/pkg", "psutil", "huggingface_hub"], capture_output=True, text=True); print(r.stderr[-400:])
r = subprocess.run([sys.executable, "-c", "import mlcodec, torch; print('mlcodec', mlcodec.__version__, 'torch', torch.__version__, torch.cuda.get_device_name(0))"], capture_output=True, text=True); print(r.stdout, r.stderr[-300:])
subprocess.Popen("cd /content && CARD_SKIP=Qwen/Qwen2.5-7B-Instruct,Qwen/Qwen2.5-Coder-7B nohup %s /content/gpu_card2.py Qwen/Qwen2.5-7B 6 > /content/card2.log 2>&1 &" % sys.executable, shell=True); print("started in the background")
