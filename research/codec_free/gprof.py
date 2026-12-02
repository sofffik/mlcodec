"""Where the GGUF repo mode spends its unpack time (weak point 2). Real files: Qwen2.5-0.5B-Instruct-GGUF, the float file
and four quants. Pack once, then unpack under the profiler (the module uses no Python threads; C calls show up as the
built-in call that made them)."""
import cProfile, io, os, pstats, shutil, sys, time
from huggingface_hub import hf_hub_download, list_repo_files
from mlcodec import gguf_repo as G

REPO = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"; WORK = os.environ.get("WORK", "/mnt/work"); DL = os.path.join(WORK, "dlp")
want = ("fp16", "q8_0", "q6_k", "q4_k_m", "q3_k_m")
files = sorted(f for f in list_repo_files(REPO) if f.endswith(".gguf") and any(w in f.lower() for w in want)); paths = [hf_hub_download(REPO, f, local_dir=DL) for f in files]
raw = sum(os.path.getsize(p) for p in paths); mb = raw / 1e6; print("files: %s | %.2f GB | %d CPUs" % (", ".join(os.path.basename(p) for p in paths), raw / 1e9, os.cpu_count()), flush=True)
box = os.path.join(WORK, "p.fdlg"); out = os.path.join(WORK, "rb"); lines = []
t = time.time(); res = G.pack(paths, box, log=lines.append); tp = time.time() - t
print("pack: %.1f s = %.0f MB/s, container %.2f %% of the files" % (tp, mb / tp, 100.0 * res["total_out"] / raw), flush=True)
for l in lines[-12:]: print("   pack log: " + str(l)[:200])
ts = []
for r in range(2):
    shutil.rmtree(out, ignore_errors=True); t = time.time(); G.unpack(box, out, log=lambda s: None); ts.append(time.time() - t)
print("unpack, plain: %s s = %.0f MB/s (best)" % (" ".join("%.1f" % x for x in ts), mb / min(ts)), flush=True)
shutil.rmtree(out, ignore_errors=True); pr = cProfile.Profile(); logl = []; t = time.time(); pr.enable(); G.unpack(box, out, log=logl.append); pr.disable(); tt = time.time() - t
print("unpack under the profiler: %.1f s" % tt)
for l in logl[-10:]: print("   unpack log: " + str(l)[:200])
for key, title in (("tottime", "by own time"), ("cumulative", "by time including callees")):
    s = io.StringIO(); pstats.Stats(pr, stream=s).strip_dirs().sort_stats(key).print_stats(22); body = s.getvalue().splitlines()
    print("--- profile, %s" % title)
    for l in body[body.index(next(x for x in body if "ncalls" in x)):][:24]: print("   " + l[:150])
print("GPROF DONE", flush=True)
