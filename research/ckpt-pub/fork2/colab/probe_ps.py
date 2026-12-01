import subprocess
print(subprocess.run("cat /content/jobs/done.txt | tr '\n' ' '; echo; ps aux | grep '[b]ig_scratch' | awk '{print $2, $13, $14, $15, $16}' | head; tail -c 200 /content/jobs/big_W12_11.log", shell=True, capture_output=True, text=True, executable="/bin/bash").stdout)
