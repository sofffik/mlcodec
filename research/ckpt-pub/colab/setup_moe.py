import os, subprocess, sys, shutil
shutil.rmtree("/content/pkg", ignore_errors=True); os.makedirs("/content/pkg")
subprocess.run(["tar", "-xzf", "/content/mlcodec_src.tar.gz", "-C", "/content/pkg"], check=True)
r = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "/content/pkg", "huggingface_hub"], capture_output=True, text=True); print(r.stderr[-300:])
r = subprocess.run([sys.executable, "-c", "import mlcodec; print('mlcodec', mlcodec.__version__)"], capture_output=True, text=True); print(r.stdout, r.stderr[-200:])
print(subprocess.run("nproc; free -g | sed -n 2p; df -h /content | tail -1", shell=True, capture_output=True, text=True).stdout)
cmd = ("cd /content && (%s /content/moe_delta.py mlabonne/Beyonder-4x7B-v3 mistralai/Mistral-7B-v0.1; "
       "rm -rf /root/.cache/huggingface/hub/models--mlabonne--Beyonder-4x7B-v3 /root/.cache/huggingface/hub/models--mistralai--Mistral-7B-v0.1; "
       "%s /content/moe_delta.py mlabonne/phixtral-4x2_8 microsoft/phi-2) > /content/moe.log 2>&1" % (sys.executable, sys.executable))
subprocess.Popen("nohup bash -c \"%s\" > /dev/null 2>&1 &" % cmd, shell=True); print("started")
