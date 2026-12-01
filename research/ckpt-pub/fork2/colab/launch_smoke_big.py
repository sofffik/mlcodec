import subprocess
subprocess.Popen("nohup bash -c 'cd /content; for a in D8w8; do SMOKE=1 ARM=$a SEED=11 STEPS=120 timeout 400 python /content/big_scratch.py /content/smoke_big_$a 2>&1 | grep -vi warn | tail -6; done; echo SMOKE_END' > /content/smoke_big5.log 2>&1 &", shell=True); print("started")
