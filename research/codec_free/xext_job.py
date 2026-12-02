"""References from another repository, on real files (container version 6). PREDICTION_xext.md.
Target: HauhauCS Gemma4-12B-QAT-Uncensored Q4_K_M (one file, no float file; 96.82 % alone).
Job k: the container of the target with reference k NAMED, not stored; then the rebuild with the reference supplied.
Also the nearest-relative score of the reference (rank_external), to compare its ranking with the measured sizes."""
import hashlib, os, shutil, sys, time
from huggingface_hub import hf_hub_download
from mlcodec import gguf_repo as G

TARGET = ("HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced", "Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf")
REFS = [("unsloth/gemma-4-12b-it-GGUF", "gemma-4-12b-it-BF16.gguf", "plain base, float", 72.26),
        ("lmstudio-community/gemma-4-12B-it-QAT-GGUF", "gemma-4-12B-it-QAT-Q4_0.gguf", "QAT base, Google's own Q4_0 quant", 21.47),
        ("huihui-ai/Huihui-gemma-4-12B-it-qat-q4_0-unquantized-abliterated-GGUF", "Huihui-gemma-4-12B-it-qat-q4_0-unquantized-abliterated-bf16.gguf", "another uncensored fine-tune of the QAT base, float", 7.13),
        ("unsloth/gemma-4-12B-it-qat-GGUF", "gemma-4-12B-it-qat-UD-Q4_K_XL.gguf", "QAT base, K-type quant", 18.45),
        ("unsloth/gemma-4-12b-it-GGUF", "gemma-4-12b-it-Q4_K_M.gguf", "plain base, same quant type", 74.06)]
WORK = os.environ.get("WORK", "/mnt/work"); DL = os.path.join(WORK, "dlx")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def main(k):
    repo, fn, what, pair = REFS[k]; t0 = time.time()
    tp = hf_hub_download(TARGET[0], TARGET[1], local_dir=os.path.join(DL, "t")); rp = hf_hub_download(repo, fn, local_dir=os.path.join(DL, "r"))
    ts, rs = os.path.getsize(tp), os.path.getsize(rp)
    print("target %.2f GB | reference %s (%s) %.2f GB | downloaded in %.0f s | free disk %.0f GB" % (ts / 1e9, fn, what, rs / 1e9, time.time() - t0, shutil.disk_usage(WORK).free / 1e9), flush=True)
    t = time.time(); rk = G.rank_external(tp, [rp]); print("nearest-relative score %.4f (%.1f s)" % (rk[0][0], time.time() - t), flush=True)
    tsha = sha(tp); rsha = sha(rp)
    box = os.path.join(WORK, "x.fdlg"); lb = []
    t = time.time(); b = G.pack([tp], box, log=lb.append, external=[rp]); tb = time.time() - t; size = os.path.getsize(box)
    for l in lb[-3:]: print("   pack log: " + str(l)[:330])
    print("XEXT reference: %s | score %.4f | container %.2f %% of the target (%.3f GB) | in the pair measurement %.2f %% | alone 96.82 %% | pack %.0f s = %.0f MB/s of the target"
          % (what, rk[0][0], 100.0 * size / ts, size / 1e9, pair, tb, ts / 1e6 / tb), flush=True)
    os.remove(tp)                                                    # the rebuild must come from the container and the reference only
    out = os.path.join(WORK, "rbx"); lu = []; t = time.time(); G.unpack(box, out, log=lu.append, external=[rp]); tu = time.time() - t
    got = sha(os.path.join(out, TARGET[1]))
    print("rebuild: %s | %.0f s = %.0f MB/s | files written: %s | reference untouched: %s"
          % ("EXACT (sha256 equal)" if got == tsha else "DIFFERENT", tu, ts / 1e6 / tu, sorted(os.listdir(out)), sha(rp) == rsha), flush=True)
    try: G.unpack(box, os.path.join(WORK, "rby"), log=lambda s: None); print("without the reference: NOT refused (wrong)")
    except ValueError as e: print("without the reference: refused - %s" % str(e)[:140])
    print("XEXT DONE", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
