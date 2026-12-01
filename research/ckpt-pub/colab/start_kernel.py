import subprocess, sys
r = subprocess.run([sys.executable, "-c", "import triton, torch; print('triton', triton.__version__, torch.cuda.get_device_name(0))"], capture_output=True, text=True); print(r.stdout, r.stderr[-300:])
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "huggingface_hub"], capture_output=True)
subprocess.Popen("cd /content && nohup %s /content/gpu_kernel.py > /content/kernel.log 2>&1 &" % sys.executable, shell=True); print("started")
