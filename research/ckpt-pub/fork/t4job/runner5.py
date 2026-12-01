"""llama.cpp vs our exact planner on a Colab T4, restart-proof. Machine 't4place'; if it vanishes, a NEW machine is made
and the list starts again from setup (code upload, package install, llama.cpp build), because nothing survives a lost
machine. Results are copied to the laptop every 60 s and MERGED, so partial work from an earlier machine is kept.
The machine is ALWAYS stopped at the end (finally), on failure and after a wall-clock limit; every colab.exe call has a
timeout that kills its whole process tree (a plain timeout once hung 43 h while the laptop slept); time is wall-clock, so
a laptop sleep cannot extend the run. On the machine each job runs under `timeout`, and a kernel watchdog thread calls
runtime.unassign() 20 min after the last job or after 5 h, in case this laptop process is gone."""
import os, subprocess, sys, time
EXE = r"C:\tmp\colabcli-venv\Scripts\colab.exe"; S = "t4place"; HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out"); TMP = os.path.join(OUT, "_tmp"); os.makedirs(TMP, exist_ok=True)
ENV = dict(os.environ, PYTHONUTF8="1", NO_COLOR="1"); LOG = open(os.path.join(OUT, "runner.log"), "a", encoding="utf-8")
LIMIT = 5.5 * 3600; START = time.time(); MACHINES = 3
MD = ("$(python -c \"from huggingface_hub import snapshot_download as s; print(s('%s', "
      "allow_patterns=['*.safetensors','*.json','merges.txt','vocab.json'], cache_dir='/content/hf'))\")")
JOBS = [("setup", "mkdir -p pkg && tar -xzf mlcodec_src.tar.gz -C pkg && pip install -q ./pkg && python -c 'from mlcodec import replay; print(\"mlreplay\", replay._L().mlr_version())'", 1200),
        ("build", "export PATH=/usr/local/cuda/bin:$PATH; cd /content && rm -rf llama.cpp && git clone -q --depth 1 https://github.com/ggml-org/llama.cpp && cd llama.cpp && cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release > /content/jobs/cmake.log 2>&1 && cmake --build build -j8 --target llama-bench llama-perplexity llama-quantize >> /content/jobs/cmake.log 2>&1 && pip install -q /content/llama.cpp/gguf-py >> /content/jobs/cmake.log 2>&1 && ls /content/llama.cpp/build/bin/llama-bench", 4800),
        ("smoke_ours", "SMOKE=1 python ours_gen.py /content/smoke", 1800),
        ("smoke_llama", "SMOKE=1 python llama_arms.py /content/smoke " + (MD % "Qwen/Qwen2.5-0.5B") + " /content/smoke/wiki.test.raw && rm -rf /content/gguf", 2400),
        ("ours", "python ours_gen.py /content/out", 7200),
        ("llama", "python llama_arms.py /content/out " + (MD % "Qwen/Qwen2.5-7B") + " /content/out/wiki.test.raw", 10800)]
CODE = ("ours_gen.py", "llama_arms.py", "mlcodec_src.tar.gz")
FILES = ["/content/out/ours_gen_results.txt", "/content/out/ours_gen.json", "/content/out/llama_results.txt", "/content/out/llama_result.json",
         "/content/smoke/ours_gen_results.txt", "/content/smoke/llama_results.txt", "/content/jobs/cmake.log", "/content/watchdog.log"]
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
def shq(s): return "'" + s.replace("'", "'\"'\"'") + "'"
def run_bg(cmd):
    p = os.path.join(TMP, "launch.py")
    open(p, "w", encoding="utf-8").write("import subprocess\nsubprocess.Popen(%r, shell=True, cwd='/content')\nprint('started')\n" % ("nohup bash -c " + shq(cmd) + " > /dev/null 2>&1 &"))
    return colab("exec", "-s", S, "-f", p, "--timeout", "60", timeout=150)
def fetch(remote, dst):
    if os.path.exists(dst): os.remove(dst)
    colab("download", "-s", S, remote, dst, timeout=200); return os.path.exists(dst)
def collect(name):
    for r in FILES + ["/content/jobs/%s.log" % name]:
        loc = os.path.join(OUT, r.replace("/content/", "").replace("/", "__")); tmp = os.path.join(TMP, "x")
        if not fetch(r, tmp): continue
        if r.endswith("results.txt") and os.path.exists(loc):          # keep the lines an earlier machine produced
            have = set(open(loc, encoding="utf-8", errors="replace").read().splitlines())
            new = [l for l in open(tmp, encoding="utf-8", errors="replace").read().splitlines() if l.strip() and l not in have]
            if new:
                with open(loc, "a", encoding="utf-8") as f: f.write("\n".join(new) + "\n")
        else: os.replace(tmp, loc)
def new_machine():
    for attempt in range(12):
        if time.time() - START > LIMIT: return False
        rc, out = colab("new", "-s", S, "--gpu", "T4", "--high-mem", timeout=500)
        if alive(): say("new T4 machine"); break
        say("no T4:", (out.strip().splitlines() or ["?"])[-1][:140]); time.sleep(300)
    else: return False
    for f in CODE: say("upload", f, colab("upload", "-s", S, os.path.join(HERE, f), "/content/" + f, timeout=400)[0])
    wp = os.path.join(TMP, "wd.py"); open(wp, "w", encoding="utf-8").write(WATCHDOG)
    say("watchdog:", colab("exec", "-s", S, "-f", wp, "--timeout", "60", timeout=150)[1].strip()[-40:])
    run_bg("mkdir -p /content/jobs /content/out /content/smoke"); return True
try:
    for machine in range(MACHINES):
        if time.time() - START > LIMIT: say("wall-clock limit reached"); break
        if not alive() and not new_machine(): say("no machine available"); break
        say("=== machine %d: %d jobs" % (machine + 1, len(JOBS))); vanished = False
        for name, cmd, lim in JOBS:
            if time.time() - START > LIMIT: say("wall-clock limit reached before", name); break
            run_bg("(timeout %d bash -c %s) > /content/jobs/%s.log 2>&1 && echo %s >> /content/jobs/done.txt || echo %s >> /content/jobs/failed.txt" % (lim, shq(cmd), name, name, name))
            say("started", name); t0 = time.time(); ok = False
            while time.time() - t0 < lim + 300 and time.time() - START < LIMIT:
                time.sleep(60)
                if not alive(): say("machine vanished during", name); vanished = True; break
                collect(name)
                d = os.path.join(TMP, "done.txt")
                if fetch("/content/jobs/done.txt", d) and name in open(d, encoding="utf-8").read().split(): ok = True; break
                fl = os.path.join(TMP, "failed.txt")
                if fetch("/content/jobs/failed.txt", fl) and name in open(fl, encoding="utf-8").read().split(): say("FAILED (error inside the job)", name); break
            if vanished: break
            collect(name)
            if not ok: say("FAILED or timed out:", name, "- stopping this machine"); break
            say("done", name, "in %.0f min" % ((time.time() - t0) / 60))
        else:
            run_bg("touch /content/jobs/ALLDONE"); collect("llama"); say("=== all jobs finished"); break
        if not vanished: break                                         # a real failure: do not burn another machine
finally:
    if alive():
        rc, out = colab("stop", "-s", S, timeout=200); say("stop rc", rc, out.strip()[-80:])
    say("machine alive after stop:", alive()); say("=== runner finished")
