import os, subprocess
for pid in os.listdir("/proc"):
    if not pid.isdigit() or int(pid) == os.getpid(): continue
    try: a = open("/proc/%s/cmdline" % pid, "rb").read().replace(b"\0", b" ").decode(errors="replace")
    except Exception: continue
    if a.startswith("python") and ".py" in a: print(pid, a[:120])
print(subprocess.run("tail -2 /content/jobs/done.txt; ls /content/out | head", shell=True, capture_output=True, text=True).stdout)
