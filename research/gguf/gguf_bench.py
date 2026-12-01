"""GGUF repo mode v0 on real quantiser repos (PREDICTION_gguf.md). For each repo: download every top-level .gguf,
pack them all into one container, rebuild every file and check its sha256 (unpack raises on any mismatch), report
per file % of its size with the cost split, the repo total, and pack / rebuild speed. For the first repo also packs the
quants WITHOUT the F16 (Q8_0 becomes the reference) = the case of a repo that ships no F16.
usage: gguf_bench.py OUT repo [repo ...]"""
import os, sys, time, shutil
from huggingface_hub import list_repo_files, hf_hub_download
from mlcodec import gguf_repo as G
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); RES = os.path.join(OUT, "gguf_results.txt")
def say(s): print(s, flush=True); open(RES, "a").write(s + "\n")
def disk(): return shutil.disk_usage("/content").free / 1e9
say("=== %s | free disk %.0f GB" % (time.strftime("%Y-%m-%d %H:%M"), disk()))
for ri, repo in enumerate(sys.argv[2:]):
    DL = "/content/dl"; shutil.rmtree(DL, ignore_errors=True)
    files = sorted(f for f in list_repo_files(repo) if f.endswith(".gguf") and "/" not in f)
    say("--- %s: %d files: %s" % (repo, len(files), ", ".join(files)))
    t0 = time.time(); paths = []
    for f in files:
        try: paths.append(hf_hub_download(repo, f, local_dir=DL))
        except Exception as e: say("   download failed %s: %r" % (f, e))
    raw = sum(os.path.getsize(p) for p in paths)
    say("   downloaded %.2f GB in %.0f s, free disk %.0f GB" % (raw / 1e9, time.time() - t0, disk()))
    runs = [("all files", paths)]
    if ri == 0:
        nof16 = [p for p in paths if not any(k in os.path.basename(p).lower() for k in ("f16", "fp16", "bf16", "f32"))]
        if len(nof16) < len(paths): runs.append(("without the F16 (Q8_0 is the reference)", nof16))
    for label, ps in runs:
        box = "/content/repo.fdlg"; rb = "/content/rebuilt"; shutil.rmtree(rb, ignore_errors=True)
        rawp = sum(os.path.getsize(p) for p in ps)
        say("   [%s] %d files, %.2f GB" % (label, len(ps), rawp / 1e9))
        t0 = time.time(); r = G.pack(ps, box, log=lambda s: say("   " + s)); tp = time.time() - t0
        t0 = time.time(); G.unpack(box, rb, log=lambda s: say("   " + s)); tu = time.time() - t0
        say("   [%s] TOTAL %.2f GB -> %.3f GB = %.2f %% of the repo | pack %.0f s (%.0f MB/s), rebuild all %.0f s (%.0f MB/s) | every file EXACT" % (
            label, rawp / 1e9, r["total_out"] / 1e9, 100.0 * r["total_out"] / rawp, tp, rawp / 1e6 / tp, tu, rawp / 1e6 / tu))
        shutil.rmtree(rb, ignore_errors=True); os.remove(box)
    shutil.rmtree(DL, ignore_errors=True)
say("GGUF DONE")
