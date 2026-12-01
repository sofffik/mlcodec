import os, signal, subprocess
# Swap the queued ablation (lossy_gpu3.py) for lossy_gpu4.py with Sofi's keep-then-drop variants - only if it has not started yet.
procs = {}
for pid in os.listdir("/proc"):
    if not pid.isdigit() or int(pid) == os.getpid(): continue
    try: procs[int(pid)] = open("/proc/%s/cmdline" % pid, "rb").read().replace(b"\0", b" ").decode(errors="replace")
    except Exception: pass
running = [p for p, a in procs.items() if a.startswith("python") and "lossy_gpu3.py" in a]
waiter = [p for p, a in procs.items() if a.startswith("bash -c") and "lossy_gpu3.py" in a]
if running:
    print("lossy_gpu3.py already running - left alone:", running)
else:
    for p in waiter: os.kill(p, signal.SIGTERM)
    cmd = ("nohup bash -c 'while ! grep -q \"==== all done\" /content/out/log.txt; do sleep 30; done; "
           "VARIANTS=exact,M0,M0clip,W16,VF,T16m8,T12m8,T12clip,T12mom200,T12mom400,mom400 EXPS=scratch TAG=_ablation python /content/lossy_gpu4.py /content/out 150 0' "
           "> /content/out/run2.log 2>&1 &")
    subprocess.Popen(cmd, shell=True); print("replaced waiter", waiter, "by the lossy_gpu4 ablation (11 variants)")
print(subprocess.run("grep -a 'data order\\|all done' /content/out/log.txt | tail -3 | cut -c1-120", shell=True, capture_output=True, text=True).stdout)
