import os, signal, subprocess
for pid in os.listdir("/proc"):
    if not pid.isdigit() or int(pid) == os.getpid(): continue
    try: a = open("/proc/%s/cmdline" % pid, "rb").read().replace(b"\0", b" ").decode(errors="replace")
    except Exception: continue
    if "moe_scratch.py" in a: os.kill(int(pid), signal.SIGTERM); print("stopped", pid, a[:80])
for f in ("/content/jobs/done.txt", "/content/jobs/failed.txt"):
    if os.path.exists(f): print(f, "->", open(f).read().split()); os.remove(f)
print(subprocess.run("tail -3 /content/moe_out/log.txt", shell=True, capture_output=True, text=True).stdout)
