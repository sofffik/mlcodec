import subprocess
print(subprocess.run("cd /content && SMOKE=1 VARIANTS=exact,T12m8 SEEDS=11 python /content/moe_scratch.py /content/moe_smoke 2>&1 | grep -v Warning | tail -8", shell=True, capture_output=True, text=True).stdout[-3000:])
