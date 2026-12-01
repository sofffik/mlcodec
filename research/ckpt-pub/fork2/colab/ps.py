import os
for pid in os.listdir("/proc"):
    if not pid.isdigit(): continue
    try: a = open("/proc/%s/cmdline" % pid, "rb").read().replace(b"\0", b" ").decode(errors="replace")
    except Exception: continue
    if "lossy_gpu" in a or "ft_home" in a: print(pid, a[:260])
