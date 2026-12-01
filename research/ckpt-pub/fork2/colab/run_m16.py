import subprocess
print(subprocess.run("python /content/m16_size.py 2>&1 | tail -4", shell=True, capture_output=True, text=True).stdout)
