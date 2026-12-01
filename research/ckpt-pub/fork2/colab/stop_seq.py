import os, signal
for pid in os.listdir("/proc"):
    if not pid.isdigit() or int(pid) == os.getpid(): continue
    try: a = open("/proc/%s/cmdline" % pid, "rb").read().replace(b"\0", b" ").decode(errors="replace")
    except Exception: continue
    if "moe_seq.sh" in a: os.kill(int(pid), signal.SIGTERM); print("stopped the MoE sequence script", pid)
    elif "moe_scratch.py" in a: print("left running:", pid, a[:60])
