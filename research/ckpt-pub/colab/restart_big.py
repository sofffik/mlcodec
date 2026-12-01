import subprocess, sys
subprocess.run("rm -f /content/card2_results.txt", shell=True)
subprocess.Popen("cd /content && nohup %s /content/gpu_card2.py Qwen/Qwen2.5-7B 4 Qwen/Qwen2.5-7B-Instruct > /content/card2.log 2>&1 &" % sys.executable, shell=True); print("restarted")
