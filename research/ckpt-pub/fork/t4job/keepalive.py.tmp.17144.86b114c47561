"""Keeps our Colab machines from being pruned: Colab drops a machine ~21 min after the last kernel EXECUTION, even while a
nohup job runs; downloads do not count (fork 2's finding, 2026-11-30). Every 4 minutes, a no-op exec on each of OUR
machines that exists (never anyone else's). Runs until the wall-clock limit; machines that a collector stopped simply stop
appearing. Every colab.exe call kills its whole process tree on timeout.
usage: keepalive.py <session> [<session> ...]     env KEEPALIVE_H (default 8)"""
import os, subprocess, sys, time
EXE = r"C:\tmp\colabcli-venv\Scripts\colab.exe"; HERE = os.path.dirname(os.path.abspath(__file__))
ENV = dict(os.environ, PYTHONUTF8="1", NO_COLOR="1"); MINE = sys.argv[1:]
LIMIT = float(os.environ.get("KEEPALIVE_H", "8")) * 3600; START = time.time()
NOOP = os.path.join(HERE, "out", "_tmp", "noop.py"); os.makedirs(os.path.dirname(NOOP), exist_ok=True)
open(NOOP, "w").write("print('alive')\n")
LOG = open(os.path.join(HERE, "out", "keepalive.log"), "a", encoding="utf-8")
def say(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
def colab(*args, timeout=150):
    pr = subprocess.Popen([EXE, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=ENV, encoding="utf-8", errors="replace")
    try:
        out, _ = pr.communicate(timeout=timeout); return pr.returncode, out or ""
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/PID", str(pr.pid), "/T", "/F"], capture_output=True)
        try: pr.communicate(timeout=30)
        except Exception: pass
        return -1, "timeout"
say("keepalive for", MINE)
while time.time() - START < LIMIT:
    rc, out = colab("sessions", timeout=120)
    live = [s for s in MINE if any(l.startswith("[%s]" % s) for l in out.splitlines())]
    for s in live:
        rc, o = colab("exec", "-s", s, "-f", NOOP, "--timeout", "60", timeout=150)
        say(s, "alive" if "alive" in o else "exec failed: %s" % o.strip()[-80:])
    time.sleep(240)
say("keepalive finished (limit)")
