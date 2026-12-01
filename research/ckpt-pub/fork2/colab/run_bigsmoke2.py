import subprocess
print(subprocess.run("cd /content && SMOKE=1 ARM=T12q8 SEED=11 STEPS=40 python /content/big_scratch.py /content/big_smoke 2>&1 | grep -v Warn | tail -2", shell=True, capture_output=True, text=True).stdout[-1500:])
