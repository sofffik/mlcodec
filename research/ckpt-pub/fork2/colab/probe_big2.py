import subprocess
print(subprocess.run("cat /content/jobs/done.txt 2>/dev/null | tr '\n' ' '; echo; pgrep -fa 'big_scratc[h].py' | cut -c1-150; tail -n 2 /content/big_out/curve.jsonl", shell=True, capture_output=True, text=True, executable="/bin/bash").stdout)
