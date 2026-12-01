import os, subprocess
for f in ("/content/driver.log", "/content/results_new.txt"):
    print("==", f, os.path.getsize(f) if os.path.exists(f) else "missing")
    if os.path.exists(f): print(open(f).read()[-1500:])
print(subprocess.run("ps aux | grep -c '[m]emtest.py\|[d]river_run'; nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader; free -g | sed -n 2p; df -h /content | tail -1", shell=True, capture_output=True, text=True).stdout)
