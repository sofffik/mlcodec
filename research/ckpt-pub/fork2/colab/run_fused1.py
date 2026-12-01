import subprocess
print(subprocess.run('cd /content && python /content/test_fused.py /content/fused_out 1 2>&1 | tail -6', shell=True, capture_output=True, text=True).stdout)
