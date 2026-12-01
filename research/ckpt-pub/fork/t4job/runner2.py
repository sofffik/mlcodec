"""Runs the T4 jobs (smoke first, full only if smoke passed) on ONE Colab machine named 't4place', copies results every
60 s, and ALWAYS stops that machine at the end (finally-block), on any job failure, and after a wall-clock limit.
Every colab.exe call has a timeout that kills its whole process tree (a plain timeout once hung 43 h while the laptop
slept). Time is wall-clock, so after a laptop sleep the loop sees the elapsed time and finishes or stops at once.
On the machine: every job runs under `timeout`, and a kernel-side watchdog thread tries runtime.unassign() 20 min after
the last job ends or after 5 h, in case this laptop process is gone. Nothing of anyone else's is touched."""
import os, subprocess, sys, time
EXE = r"C:\tmp\colabcli-venv\Scripts\colab.exe"; S = "t4place"; HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out"); TMP = os.path.join(OUT, "_tmp"); os.makedirs(TMP, exist_ok=True)
ENV = dict(os.environ, PYTHONUTF8="1", NO_COLOR="1"); LOG = open(os.path.join(OUT, "runner.log"), "a", encoding="utf-8")
LIMIT = 4.6 * 3600; START = time.time()
JOBS = [("wait_smoke_place", "while ! grep -qw smoke_place /content/jobs/done.txt /content/jobs/failed.txt 2>/dev/null; do sleep 20; done; grep -qw smoke_place /content/jobs/done.txt", 2400),
        ("build_and_kstep", "(export PATH=/usr/local/cuda/bin:$PATH; cd /content && rm -rf llama.cpp && git clone -q --depth 1 https://github.com/ggml-org/llama.cpp && cd llama.cpp && cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release > /content/jobs/cmake.log 2>&1 && cmake --build build -j8 --target llama-bench llama-perplexity llama-quantize >> /content/jobs/cmake.log 2>&1 && pip install -q /content/llama.cpp/gguf-py >> /content/jobs/cmake.log 2>&1; echo BUILD_RC $? >> /content/jobs/cmake.log) & python kstep.py /content/out; wait; grep -q 'BUILD_RC 0' /content/jobs/cmake.log && ls /content/llama.cpp/build/bin/llama-bench", 4800),
        ("smoke_ours", "SMOKE=1 python ours_gen.py /content/smoke", 1800),
        ("smoke_llama", "SMOKE=1 python llama_arms.py /content/smoke $(python -c \"from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen2.5-0.5B', allow_patterns=['*.safetensors','*.json','merges.txt','vocab.json'], cache_dir='/content/hf'))\") /content/smoke/wiki.test.raw && rm -rf /content/gguf", 2400),
        ("ours", "python ours_gen.py /content/out", 7200),
        ("llama", "python llama_arms.py /content/out $(python -c \"from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen2.5-7B', allow_patterns=['*.safetensors','*.json','merges.txt','vocab.json'], cache_dir='/content/hf'))\") /content/out/wiki.test.raw", 9000)]
FILES = ["/content/out/kstep_results.txt", "/content/out/ours_gen_results.txt", "/content/out/ours_gen.json", "/content/out/llama_results.txt", "/content/out/llama_result.json", "/content/smoke/ours_gen_results.txt", "/content/smoke/llama_results.txt", "/content/jobs/cmake.log",
         "/content/smoke/kstep_results.txt", "/content/smoke/place_results.txt", "/content/watchdog.log"]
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
    rc, out = colab("sessions", timeout=90); return any(l.startswith("[%s]" % S) for l in out.splitlines())
def shq(s): return "'" + s.replace("'", "'\"'\"'") + "'"
def run_bg(cmd):
    p = os.path.join(TMP, "launch.py")
    open(p, "w", encoding="utf-8").write("import subprocess\nsubprocess.Popen(%r, shell=True, cwd='/content')\nprint('started')\n" % ("nohup bash -c " + shq(cmd) + " > /dev/null 2>&1 &"))
    return colab("exec", "-s", S, "-f", p, "--timeout", "60", timeout=150)
def fetch(remote, dst):
    if os.path.exists(dst): os.remove(dst)
    colab("download", "-s", S, remote, dst, timeout=150); return os.path.exists(dst)
def collect(name):
    for r in FILES + ["/content/jobs/%s.log" % name]:
        loc = os.path.join(OUT, r.replace("/content/", "").replace("/", "__")); tmp = os.path.join(TMP, "x")
        if fetch(r, tmp): os.replace(tmp, loc)
WATCHDOG = r'''
import threading, time, os
def _wd():
    t0 = time.time(); end = None
    while True:
        time.sleep(30)
        if end is None and os.path.exists("/content/jobs/ALLDONE"): end = time.time()
        if (end is not None and time.time() - end > 1200) or time.time() - t0 > 5 * 3600:
            open("/content/watchdog.log", "a").write("%s unassign\n" % time.ctime())
            try:
                from google.colab import runtime; runtime.unassign()
            except Exception as e: open("/content/watchdog.log", "a").write("unassign failed: %r\n" % (e,))
            return
threading.Thread(target=_wd, daemon=True).start(); print("watchdog started")
'''
try:
    existed = False
    for attempt in range(12):
        if alive(): say("machine exists already"); existed = True; break
        rc, out = colab("new", "-s", S, "--gpu", "T4", "--high-mem", timeout=400)
        if alive(): say("new T4 machine"); break
        say("no T4:", (out.strip().splitlines() or ["?"])[-1][:140]); time.sleep(300)
    else: say("no machine in 1 h, giving up"); sys.exit(1)
    for f in ("kstep.py", "place_t4.py", "ours_gen.py", "llama_arms.py") + (() if existed else ("mlcodec_src.tar.gz",)): say("upload", f, colab("upload", "-s", S, os.path.join(HERE, f), "/content/" + f, timeout=300)[0])
    if existed: JOBS = [j for j in JOBS if j[0] != "setup"]
    wp = os.path.join(TMP, "wd.py"); open(wp, "w", encoding="utf-8").write(WATCHDOG); say("watchdog:", colab("exec", "-s", S, "-f", wp, "--timeout", "60", timeout=150)[1].strip()[-60:])
    run_bg("mkdir -p /content/jobs /content/out /content/smoke")
    for name, cmd, lim in JOBS:
        if time.time() - START > LIMIT: say("wall-clock limit reached before", name); break
        run_bg("(timeout %d bash -c %s) > /content/jobs/%s.log 2>&1 && echo %s >> /content/jobs/done.txt || echo %s >> /content/jobs/failed.txt" % (lim, shq(cmd), name, name, name))
        say("started", name); t0 = time.time(); ok = False; failed = False
        while time.time() - t0 < lim + 300 and time.time() - START < LIMIT:
            time.sleep(60)
            if not alive(): say("machine vanished during", name); failed = True; break
            collect(name)
            d = os.path.join(TMP, "done.txt")
            if fetch("/content/jobs/done.txt", d) and name in open(d, encoding="utf-8").read().split(): ok = True; break
            fl = os.path.join(TMP, "failed.txt")
            if fetch("/content/jobs/failed.txt", fl) and name in open(fl, encoding="utf-8").read().split(): failed = True; break
        collect(name)
        if not ok: say("FAILED or timed out:", name, "- stopping"); break
        say("done", name, "in %.0f min" % ((time.time() - t0) / 60))
    run_bg("touch /content/jobs/ALLDONE"); collect("place")
finally:
    if alive():
        rc, out = colab("stop", "-s", S, timeout=180); say("stop rc", rc, out.strip()[-80:])
    say("machine alive after stop:", alive()); say("=== runner finished")
