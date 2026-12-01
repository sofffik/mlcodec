"""Thin laptop side of the Colab comparison: make a T4 if needed, start /content/all.sh (which does the whole chain by
itself and is restart-safe through its .ok markers), then download results every 2 minutes.
If THIS process dies, the machine keeps working and its own watchdog unassigns it 20 min after ALLDONE or after 5 h, so
nothing is lost: starting this script again re-attaches and continues. Time is wall-clock, so a laptop sleep cannot
extend the run; every colab.exe call kills its whole process tree on timeout."""
import os, subprocess, sys, time
EXE = r"C:\tmp\colabcli-venv\Scripts\colab.exe"; S = "t4place"; HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out"); TMP = os.path.join(OUT, "_tmp"); os.makedirs(TMP, exist_ok=True)
ENV = dict(os.environ, PYTHONUTF8="1", NO_COLOR="1"); LOG = open(os.path.join(OUT, "collect.log"), "a", encoding="utf-8")
LIMIT = float(os.environ.get("LIMIT_H", "5.5")) * 3600; START = time.time()
MAIN = "all.sh"                           # the chain this machine runs
CODE = ("ours_gen.py", "place_t4.py", "llama_arms.py", "versions_bench.py", "mlcodec_src.tar.gz", "all.sh", "build.sh")
FILES = ["/content/out/versions_results.txt", "/content/jobs/versions_test.log", "/content/out/ours_gen_results.txt", "/content/out/ours_gen.json", "/content/out/llama_results.txt", "/content/out/llama_result.json",
         "/content/smoke/ours_gen_results.txt", "/content/smoke/llama_results.txt", "/content/jobs/all.log", "/content/jobs/cmake.log", "/content/watchdog.log"]
WATCHDOG = '''
import threading, time, os
def _wd():
    t0 = time.time(); end = None
    while True:
        time.sleep(30)
        if end is None and os.path.exists("/content/jobs/ALLDONE"): end = time.time()
        if (end is not None and time.time() - end > 1200) or time.time() - t0 > 5 * 3600:
            open("/content/watchdog.log", "a").write("%s unassign\\n" % time.ctime())
            try:
                from google.colab import runtime; runtime.unassign()
            except Exception as e: open("/content/watchdog.log", "a").write("unassign failed: %r\\n" % (e,))
            return
threading.Thread(target=_wd, daemon=True).start(); print("watchdog started")
'''
NOOP = os.path.join(TMP, "noop.py"); open(NOOP, "w").write("print('alive')")
def say(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
def colab(*args, timeout=300):
    pr = subprocess.Popen([EXE, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=ENV, encoding="utf-8", errors="replace")
    try:
        out, _ = pr.communicate(timeout=timeout); return pr.returncode, out or ""
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/PID", str(pr.pid), "/T", "/F"], capture_output=True)
        try: pr.communicate(timeout=30)
        except Exception: pass
        return -1, "timeout"
def alive():
    rc, out = colab("sessions", timeout=120); return any(l.startswith("[%s]" % S) for l in out.splitlines())
def fetch(remote, dst):
    if os.path.exists(dst): os.remove(dst)
    colab("download", "-s", S, remote, dst, timeout=200); return os.path.exists(dst)
def collect():
    for r in FILES:
        loc = os.path.join(OUT, r.replace("/content/", "").replace("/", "__")); tmp = os.path.join(TMP, "x")
        if not fetch(r, tmp): continue
        if r.endswith("results.txt") and os.path.exists(loc):            # keep lines an earlier machine produced
            have = set(open(loc, encoding="utf-8", errors="replace").read().splitlines())
            new = [l for l in open(tmp, encoding="utf-8", errors="replace").read().splitlines() if l.strip() and l not in have]
            if new:
                with open(loc, "a", encoding="utf-8") as f: f.write("\n".join(new) + "\n")
        else: os.replace(tmp, loc)
def start_machine():
    for attempt in range(12):
        if time.time() - START > LIMIT: return False
        for gpu in os.environ.get("GPUS", "T4,L4,A100").split(","):
            rc, out = colab("new", "-s", S, "--gpu", gpu, *(["--high-mem"] if gpu == "T4" else []), timeout=500)
            if alive(): say("new machine, card", gpu); break
            say("no %s:" % gpu, (out.strip().splitlines() or ["?"])[-1][:120])
        if alive(): break
        time.sleep(240)
    else: return False
    for f in CODE: say("upload", f, colab("upload", "-s", S, os.path.join(HERE, f), "/content/" + f, timeout=400)[0])
    wp = os.path.join(TMP, "wd.py"); open(wp, "w", encoding="utf-8").write(WATCHDOG)
    say("watchdog:", colab("exec", "-s", S, "-f", wp, "--timeout", "60", timeout=150)[1].strip()[-40:])
    return True
def launch():
    wipe = os.path.join(TMP, "wipe.py")                      # clear markers an earlier, killed run may have left
    open(wipe, "w", encoding="utf-8").write(
        "import subprocess\n"
        "subprocess.run('rm -f /content/jobs/*.failed /content/jobs/ALLDONE', shell=True)\n"
        "print('markers cleared')\n")
    colab("exec", "-s", S, "-f", wipe, "--timeout", "60", timeout=150)
    p = os.path.join(TMP, "go.py")
    open(p, "w", encoding="utf-8").write("import subprocess\nsubprocess.Popen('nohup bash /content/%s > /dev/null 2>&1 &', shell=True, cwd='/content')\nprint('%s started')\n" % (MAIN, MAIN))
    # VERIFY the chain really started: on 2026-11-30 a launch call timed out, nothing ran, and the machine sat idle while
    # this collector waited. The chain's own lock makes a second launch harmless if the first one did start after all.
    for attempt in range(3):
        say("launch attempt %d:" % (attempt + 1), colab("exec", "-s", S, "-f", p, "--timeout", "240", timeout=300)[1].strip()[-40:])
        for _ in range(4):
            time.sleep(30)
            if fetch("/content/jobs/all.log", os.path.join(TMP, "l")): say("chain is running (its log exists)"); return True
    say("the chain did NOT start after 3 launches"); return False
done = False
try:
    for machine in range(3):
        if time.time() - START > LIMIT: say("wall-clock limit reached"); break
        fresh = False
        if not alive():
            if not start_machine(): say("no machine available"); break
            fresh = True
        if not launch(): break                                            # nothing runs: stop the machine (finally)
        vanished = False
        while time.time() - START < LIMIT:
            time.sleep(120)
            if not alive() and not alive():            # twice: one failed "sessions" call is not a lost machine
                say("machine vanished; taking a new one, which starts from scratch (markers are lost)"); vanished = True; break
            collect()
            colab("exec", "-s", S, "-f", NOOP, "--timeout", "60", timeout=150)   # keep-alive: Colab prunes ~21 min after the last EXECUTION; downloads do not count
            if fetch("/content/jobs/ALLDONE", os.path.join(TMP, "d")): collect(); say("=== ALL JOBS FINISHED"); done = True; break
            for bad in ("setup", "build"):
                if fetch("/content/jobs/%s.failed" % bad, os.path.join(TMP, "f")): collect(); say("=== %s FAILED on the machine" % bad); done = True; break
            if done: break
        if done or not vanished: break
finally:
    if alive():
        say("stop rc", colab("stop", "-s", S, timeout=200)[0])
    say("machine alive after stop:", alive()); say("=== collector finished")
