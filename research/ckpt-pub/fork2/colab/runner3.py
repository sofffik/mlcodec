"""Runs a list of short GPU jobs on a Colab machine that may vanish at any time (they did after 20-100 minutes today).
For each job: make sure the machine 'fork2' exists (create A100, else L4; upload code and the tokenised data), start
the job in the background on the machine, copy its results to the laptop every 60 s, and go on when the job has
written its done-marker. If the machine disappears, a new one is made and the unfinished job starts again.
Result lines are MERGED into the laptop copies (a new machine starts with empty files), never overwritten.
Nothing of anyone else's is stopped. When all jobs are done the machine is stopped (results are already copied).
usage: python runner.py jobs.txt      (lines 'name|shell command run in /content'; '#' = comment)"""
import os, subprocess, sys, time
EXE = r"C:\tmp\colabcli-venv\Scripts\colab.exe"; S = os.environ.get("RUNNER_SESSION", "fork2"); HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL = os.path.join(HERE, os.environ.get("RUNNER_DIR", "runner_out")); os.makedirs(LOCAL, exist_ok=True); TMP = os.path.join(LOCAL, "_tmp"); os.makedirs(TMP, exist_ok=True)
CODE = ["lossy_gpu5.py", "lossy_gpu6.py", "ft_home.py", "fused_opt.py", "test_fused.py", "moe_scratch.py", "bench_opt.py", "big_scratch.py", "prep_wiki.py", "moe_seq.sh"]
DATA = r"H:\My Drive\lossy_gpu\out\wt103_pythia_ids.npz"
ENV = dict(os.environ, PYTHONUTF8="1", NO_COLOR="1")
LOG = open(os.path.join(LOCAL, "runner.log"), "a", encoding="utf-8")
RESULTS = {"/content/out/results.jsonl": "results.jsonl", "/content/ft_out/results.jsonl": "ft_results.jsonl", "/content/fused_out/results.jsonl": "fused_results.jsonl", "/content/moe_out/results.jsonl": "moe_results.jsonl", "/content/big_out/results.jsonl": "big_results.jsonl", "/content/big_out/curve.jsonl": "big_curve.jsonl", "/content/ft_out_lr3e-6/results.jsonl": "ft_lr3e-6.jsonl", "/content/ft_out_lr1e-6/results.jsonl": "ft_lr1e-6.jsonl"}
LOGS = {"/content/out/log.txt": "log.txt", "/content/ft_out/log.txt": "ft_log.txt", "/content/fused_out/log.txt": "fused_log.txt", "/content/moe_out/log.txt": "moe_log.txt", "/content/big_out/log.txt": "big_log.txt"}
def say(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
def colab(*args, timeout=300):
    try:
        r = subprocess.run([EXE, *args], capture_output=True, text=True, timeout=timeout, env=ENV, encoding="utf-8", errors="replace"); return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired: return -1, "timeout"
def alive():
    rc, out = colab("sessions", timeout=90); return any(l.startswith("[%s]" % S) for l in out.splitlines())
def shq(s): return "'" + s.replace("'", "'\"'\"'") + "'"
def run_bg(cmd):
    p = os.path.join(TMP, "launch.py")
    open(p, "w", encoding="utf-8").write("import subprocess\nsubprocess.Popen(%r, shell=True, cwd='/content')\nprint('started')\n" % ("nohup bash -c " + shq(cmd) + " > /dev/null 2>&1 &"))
    return colab("exec", "-s", S, "-f", p, "--timeout", "60", timeout=150)
def fetch(remote, dst):
    if os.path.exists(dst): os.remove(dst)
    rc, out = colab("download", "-s", S, remote, dst, timeout=150); return os.path.exists(dst)
def merge(src, dst):
    have = set(open(dst, encoding="utf-8").read().splitlines()) if os.path.exists(dst) else set()
    new = [l for l in open(src, encoding="utf-8").read().splitlines() if l.strip() and l not in have]
    if new:
        with open(dst, "a", encoding="utf-8") as f: f.write("\n".join(new) + "\n")
    return len(new)
def make():
    for gpu in os.environ.get("GPUS", "A100,L4").split(","):
        rc, out = colab("new", "-s", S, "--gpu", gpu, timeout=400)
        if alive():
            say("new machine:", gpu)
            for f in CODE: colab("upload", "-s", S, os.path.join(HERE, f), "/content/" + f, timeout=200)
            run_bg("mkdir -p /content/out /content/ft_out /content/fused_out /content/jobs; pip -q install peft bitsandbytes > /content/pip.log 2>&1; pip -q uninstall -y torchao >> /content/pip.log 2>&1; echo ready > /content/ready.txt")
            rc, out = colab("upload", "-s", S, DATA, "/content/out/wt103_pythia_ids.npz", timeout=1200); say("data upload rc", rc)
            for _ in range(30):
                if fetch("/content/ready.txt", os.path.join(TMP, "ready.txt")): break
                time.sleep(15)
            return gpu
        say("could not get", gpu, "-", (out.strip().splitlines() or ["?"])[-1][:140])
    return None
def done_jobs():
    p = os.path.join(LOCAL, "jobs_done.txt"); return set(l.strip() for l in open(p, encoding="utf-8")) if os.path.exists(p) else set()
def collect(name):
    for remote, local in RESULTS.items():
        tmp = os.path.join(TMP, local)
        if fetch(remote, tmp): merge(tmp, os.path.join(LOCAL, local))
    for remote, local in list(LOGS.items()) + [("/content/jobs/%s.log" % name, name + ".log")]:
        tmp = os.path.join(TMP, local)
        if fetch(remote, tmp): os.replace(tmp, os.path.join(LOCAL, local))
jobs = [l.rstrip("\n").split("|", 1) for l in open(sys.argv[1], encoding="utf-8") if l.strip() and not l.startswith("#")]
say("=== %d jobs" % len(jobs))
for name, cmd in jobs:
    if name in done_jobs(): say("skip (done)", name); continue
    for attempt in range(4):
        while not alive():
            if not make(): say("no machine available, waiting 5 min"); time.sleep(300)
        run_bg("(%s) > /content/jobs/%s.log 2>&1 && echo %s >> /content/jobs/done.txt || echo %s >> /content/jobs/failed.txt" % (cmd, name, name, name)); say("started", name, "attempt", attempt + 1)
        t0 = time.time(); ok = False
        while time.time() - t0 < 4 * 3600:
            time.sleep(60)
            if not alive(): say("machine vanished during", name); break
            collect(name)
            d = os.path.join(TMP, "done.txt")
            if fetch("/content/jobs/done.txt", d) and name in open(d, encoding="utf-8").read().split(): ok = True; break
            fl = os.path.join(TMP, "failed.txt")
            if fetch("/content/jobs/failed.txt", fl) and name in open(fl, encoding="utf-8").read().split(): say("FAILED (python error)", name); collect(name); break
        if ok:
            collect(name); open(os.path.join(LOCAL, "jobs_done.txt"), "a", encoding="utf-8").write(name + "\n"); say("done", name, "in %.0f min" % ((time.time() - t0) / 60)); break
    else: say("GAVE UP on", name)
if alive(): rc, out = colab("stop", "-s", S, timeout=120); say("machine stopped")
say("=== all jobs finished")
