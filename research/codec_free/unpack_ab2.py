"""GGUF unpack before and after the wrapper changes of commit 3771e8b, on the SAME machine and the same container,
interleaved (the two profile runs were on different CPUs, so they do not give the gain)."""
import os, shutil, sys, time
import mlcodec
from huggingface_hub import hf_hub_download, list_repo_files
pk = os.path.dirname(mlcodec.__file__); here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "gguf_repo_before.py"), encoding="utf-8").read().replace("_ggufq as GQ", "_old_ggufq as GQ")
open(os.path.join(pk, "_old_repo.py"), "w", encoding="utf-8").write(src); shutil.copy(os.path.join(here, "_ggufq_before.py"), os.path.join(pk, "_old_ggufq.py"))
from mlcodec import gguf_repo as NEW, _old_repo as OLD

REPO = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"; WORK = os.environ.get("WORK", "/mnt/work"); DL = os.path.join(WORK, "dlp")
want = ("fp16", "q8_0", "q6_k", "q4_k_m", "q3_k_m")
files = sorted(f for f in list_repo_files(REPO) if f.endswith(".gguf") and any(w in f.lower() for w in want)); paths = [hf_hub_download(REPO, f, local_dir=DL) for f in files]
mb = sum(os.path.getsize(p) for p in paths) / 1e6; box = os.path.join(WORK, "p.fdlg"); out = os.path.join(WORK, "rb")
tp = {}
for nm, V in (("before", OLD), ("after", NEW)):
    t = time.time(); V.pack(paths, box + nm, log=lambda s: None); tp[nm] = time.time() - t
same = open(box + "before", "rb").read() == open(box + "after", "rb").read()
print("%d files, %.0f MB, %d CPUs | pack before %.1f s, after %.1f s | the two containers are byte-identical: %s" % (len(paths), mb, os.cpu_count(), tp["before"], tp["after"], same), flush=True)
ts = {"before": [], "after": []}
for r in range(4):
    for nm, V in ((("after", NEW), ("before", OLD)) if r % 2 else (("before", OLD), ("after", NEW))):
        shutil.rmtree(out, ignore_errors=True); lg = []; t = time.time(); V.unpack(box + "after", out, log=lg.append); ts[nm].append(time.time() - t)
        assert sum("EXACT" in str(l) for l in lg) == len(paths), lg
for nm in ("before", "after"):
    print("unpack %s: %s s | best %.0f MB/s, median %.0f MB/s, every file exact" % (nm, " ".join("%.1f" % x for x in ts[nm]), mb / min(ts[nm]), mb / sorted(ts[nm])[1]), flush=True)
print("gain (best against best): %.2fx" % (min(ts["before"]) / min(ts["after"])))
print("UNPACK_AB2 DONE", flush=True)
