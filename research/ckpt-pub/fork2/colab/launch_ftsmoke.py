import subprocess
cmd = ("nohup bash -c 'pip -q install peft bitsandbytes > /content/pip2.log 2>&1; "
       "SMOKE=1 CAP_GB=16 python /content/ft_home.py /content/ft_smoke' > /content/ft_smoke.log 2>&1 &")
subprocess.Popen(cmd, shell=True); print("smoke test started")
