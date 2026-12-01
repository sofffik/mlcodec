import os, subprocess
os.makedirs("/content/out", exist_ok=True)
subprocess.run("pip -q install pyarrow transformers > /content/pip.log 2>&1", shell=True)
subprocess.Popen("nohup python /content/lossy_gpu.py /content/out 45 30 > /content/out/run.log 2>&1 &", shell=True)
print("started; GPU:", subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())
