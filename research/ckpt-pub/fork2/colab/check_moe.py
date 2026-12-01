import os
for pid in os.listdir("/proc"):
    if not pid.isdigit() or int(pid) == os.getpid(): continue
    try: a = open("/proc/%s/cmdline" % pid, "rb").read().replace(b"\0", b" ").decode(errors="replace")
    except Exception: continue
    if "moe_scratch.py" in a and a.startswith("python"): print("running", pid, a[:90])
for f in ("/content/jobs/done.txt", "/content/jobs/failed.txt"): print(f, open(f).read().split() if os.path.exists(f) else "absent")
