import os, signal, subprocess
for pid in os.listdir("/proc"):
    if not pid.isdigit() or int(pid) == os.getpid(): continue
    try: a = open("/proc/%s/cmdline" % pid, "rb").read().replace(b"\0", b" ").decode(errors="replace")
    except Exception: continue
    if "moe_scratch.py" in a or ("for j in" in a and "moe" in a): os.kill(int(pid), signal.SIGTERM); print("stopped", pid, a[:70])
subprocess.Popen("nohup bash /content/moe_seq.sh > /content/jobs/moe_a100.log 2>&1 &", shell=True, cwd="/content"); print("relaunched: wiki 12, edu 11, edu 12")
