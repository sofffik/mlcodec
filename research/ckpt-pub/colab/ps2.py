import subprocess
print(subprocess.run("ps -eo pid,etime,rss,cmd | grep [m]oe_delta; free -g | sed -n 2p; du -sh /root/.cache/huggingface/hub/* 2>/dev/null; dmesg 2>/dev/null | grep -i -c kill; tail -c 600 /content/moe.log | tr '\r' '\n' | tail -4", shell=True, capture_output=True, text=True).stdout)
