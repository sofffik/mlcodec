import subprocess
subprocess.Popen("nohup bash -c 'cd /content && python /content/test_fused.py /content/fused_out 1' > /content/fused1.log 2>&1 &", shell=True); print("part 1 started")
