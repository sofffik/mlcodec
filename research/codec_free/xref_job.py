"""A quant repository with no float file of its own (HauhauCS Gemma4-12B-QAT-Uncensored, Q4_K_M only: 96.8 % alone).
What does its file cost when a file of the BASE model from another repository is already in the store?
Marginal cost = size(container of [reference, file]) - size(container of [reference]). PREDICTION_xref.md."""
import os, shutil, sys, time
from huggingface_hub import hf_hub_download
from mlcodec import gguf_repo as G

TARGET = ("HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced", "Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf")
REFS = [("unsloth/gemma-4-12b-it-GGUF", "gemma-4-12b-it-BF16.gguf", "plain base, float"),
        ("lmstudio-community/gemma-4-12B-it-QAT-GGUF", "gemma-4-12B-it-QAT-Q4_0.gguf", "QAT base, Google's own Q4_0 quant"),
        ("huihui-ai/Huihui-gemma-4-12B-it-qat-q4_0-unquantized-abliterated-GGUF", "Huihui-gemma-4-12B-it-qat-q4_0-unquantized-abliterated-bf16.gguf", "another uncensored fine-tune of the QAT base, float"),
        ("unsloth/gemma-4-12B-it-qat-GGUF", "gemma-4-12B-it-qat-UD-Q4_K_XL.gguf", "QAT base, K-type quant"),
        ("unsloth/gemma-4-12b-it-GGUF", "gemma-4-12b-it-Q4_K_M.gguf", "plain base, same quant type")]
WORK = os.environ.get("WORK", "/mnt/work"); DL = os.path.join(WORK, "dlx")


def free(): return shutil.disk_usage(WORK).free / 1e9


def main(k):
    repo, fn, what = REFS[k]; t0 = time.time()
    tp = hf_hub_download(TARGET[0], TARGET[1], local_dir=os.path.join(DL, "t")); rp = hf_hub_download(repo, fn, local_dir=os.path.join(DL, "r"))
    ts, rs = os.path.getsize(tp), os.path.getsize(rp)
    print("target %s %.2f GB | reference %s/%s (%s) %.2f GB | downloaded in %.0f s | free disk %.0f GB" % (TARGET[1], ts / 1e9, repo, fn, what, rs / 1e9, time.time() - t0, free()), flush=True)
    box = os.path.join(WORK, "x.fdlg"); la = []; lb = []
    t = time.time(); a = G.pack([rp], box, log=la.append); ta = time.time() - t; alone = a["total_out"]; os.remove(box)
    print("reference alone: %.2f %% of its size (%.0f s)" % (100.0 * alone / rs, ta), flush=True)
    t = time.time(); b = G.pack([rp, tp], box, log=lb.append); tb = time.time() - t; both = b["total_out"]
    for l in lb[-6:]: print("   pair log: " + str(l)[:300])
    marg = both - alone
    print("XREF %s | reference: %s | target alone 96.82 %% (run 7) | target given the reference %.2f %% of its size (%.2f GB -> %.2f GB) | pair %.2f %% of both | pack %.0f MB/s"
          % (TARGET[0], what, 100.0 * marg / ts, ts / 1e9, marg / 1e9, 100.0 * both / (ts + rs), (ts + rs) / 1e6 / tb), flush=True)
    need = (ts + rs) / 1e9 + 3
    if free() < need: print("unpack check SKIPPED: %.0f GB free, %.0f needed" % (free(), need)); return
    out = os.path.join(WORK, "rbx"); lu = []; t = time.time(); G.unpack(box, out, log=lu.append); tu = time.time() - t
    print("unpack: %s | %.0f s = %.0f MB/s" % ("; ".join(str(l).strip()[:70] for l in lu[-3:]), tu, (ts + rs) / 1e6 / tu), flush=True)
    print("XREF DONE", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
