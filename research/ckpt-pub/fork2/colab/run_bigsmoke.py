import subprocess
print(subprocess.run("cd /content && for a in exact T12m8 T12m8rc; do SMOKE=1 ARM=$a SEED=11 STEPS=40 python /content/big_scratch.py /content/big_smoke 2>&1 | grep -v Warn | tail -2; done", shell=True, capture_output=True, text=True).stdout[-2500:])
