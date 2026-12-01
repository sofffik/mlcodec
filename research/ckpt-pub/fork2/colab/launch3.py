import subprocess
# replace the queued ablation (lossy_gpu2.py) by the wider one (lossy_gpu3.py); the main run (lossy_gpu.py) is not touched
print(subprocess.run("pkill -f lossy_gpu2.py; sleep 1; pgrep -fa lossy_gpu | cut -c1-120", shell=True, capture_output=True, text=True).stdout)
cmd = ("nohup bash -c 'while ! grep -q \"==== all done\" /content/out/log.txt; do sleep 30; done; "
       "VARIANTS=exact,M0,M0clip,W16,VF,T16m8,T12m8,T12clip EXPS=scratch TAG=_ablation python /content/lossy_gpu3.py /content/out 110 0' "
       "> /content/out/run2.log 2>&1 &")
subprocess.Popen(cmd, shell=True); print("wider ablation queued after the first run")
