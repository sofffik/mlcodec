"""laws='predict' against laws='fast' on real files: size, pack speed, rebuild speed. PREDICTION_lawopt.md.
Job 0: HauhauCS Q4_K_M (7.4 GB) with the QAT base K-type quant as the outside reference.
Job 1: Sharp-Spark Q6_K_XL (3.6 GB) with a Q8_0 of the same model from another repository.
Job 2: a whole repository with its own float file (unsloth/Qwen3.5-0.8B-GGUF, 25 files, 14 GB), no outside file."""
import hashlib, os, shutil, sys, time
from huggingface_hub import hf_hub_download, snapshot_download
from mlcodec import gguf_repo as G

CASES = [("HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced", "Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf", "unsloth/gemma-4-12B-it-qat-GGUF", "gemma-4-12B-it-qat-UD-Q4_K_XL.gguf"),
         ("peculiar-ragdoll/Sharp-Spark-X2.5-4B-GGUF", "Sharp-Spark-X2.5-4B-Q6_K_XL.gguf", "abenzerps/Spark-X2.5-4B-GGUF", "Spark-X2.5-4B-Q8_0.gguf"),
         ("unsloth/Qwen3.5-0.8B-GGUF", None, None, None)]
WORK = os.environ.get("WORK", "/mnt/work")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def main(k):
    repo, fn, xrepo, xfn = CASES[k]
    if fn is None:
        d = snapshot_download(repo, local_dir=os.path.join(WORK, "dl"), allow_patterns=["*.gguf"])
        files = sorted(os.path.join(r, f) for r, _, fs in os.walk(d) for f in fs if f.endswith(".gguf")); ext = []
    else:
        files = [hf_hub_download(repo, fn, local_dir=os.path.join(WORK, "dlt"))]; ext = [hf_hub_download(xrepo, xfn, local_dir=os.path.join(WORK, "dlr"))]
    raw = sum(os.path.getsize(p) for p in files); hashes = {os.path.basename(p): sha(p) for p in files}
    print("%s: %d file(s), %.2f GB | outside reference: %s" % (repo, len(files), raw / 1e9, xfn), flush=True)
    for laws in ("predict", "fast"):
        box = os.path.join(WORK, "b_%s.fdlg" % laws); t = time.time(); G.pack(files, box, log=lambda s: None, external=ext, laws=laws); tp = time.time() - t; size = os.path.getsize(box)
        out = os.path.join(WORK, "rb_%s" % laws); t = time.time(); G.unpack(box, out, log=lambda s: None, external=ext); tu = time.time() - t
        ok = sorted(os.listdir(out)) == sorted(hashes) and all(sha(os.path.join(out, f)) == h for f, h in hashes.items()); shutil.rmtree(out); os.remove(box)
        print("LAWOPT %s | laws=%-7s | container %.2f %% of raw (%.3f GB) | pack %.0f s = %.1f MB/s | rebuild %.0f s = %.1f MB/s | %s"
              % (repo, laws, 100.0 * size / raw, size / 1e9, tp, raw / 1e6 / tp, tu, raw / 1e6 / tu, "EXACT (sha256)" if ok else "DIFFERENT"), flush=True)
    print("LAWOPT DONE", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
