import subprocess
r = subprocess.run("cd /content && for a in W12 T12m8; do SMOKE=1 ARM=$a SEED=11 STEPS=120 timeout 300 python /content/big_scratch.py /content/smoke_big_$a 2>&1 | grep -vi warn | tail -4; done", shell=True, capture_output=True, text=True, executable="/bin/bash")
print(r.stdout[-3000:], r.stderr[-1000:])
