"""Round 60: how far the GGUF storage idea goes.
(a) predict the small quant's own block law (d, dmin, scales) from the reference reconstruction, not just its codes;
(b) chain: Q4_K against Q6_K as well as against Q8_0, to see whether any neighbour works as the reference;
(c) reproduce: re-quantise the repo's own F16 file with llama-quantize and compare bytes with the published quant.
usage: repo_store.py <repo:file,...> [--f16 <file suffix>] [--quant Q4_K_M,Q6_K]"""
import os, re, subprocess, sys, shutil, hashlib
import numpy as np
from huggingface_hub import hf_hub_download, list_repo_files
from gguf import GGUFReader
import gguf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_why import FIELDS, CODEB, CHUNK, ent, codes
DL = "/tmp/dl60"
B = next((d for d in ("/content/llama.cpp/build/bin", "/tmp/llama.cpp/build/bin") if os.path.isdir(d)), "/tmp/llama.cpp/build/bin")
def part_a_b(small, big, ty, label):
    """residual of the codes AND of the block law, with `big` as the reference"""
    rs = GGUFReader(small); rb = GGUFReader(big); byname = {t.name: t for t in rb.tensors}
    bs, wpb, fl = FIELDS[ty]; hist = np.zeros(257, np.int64)
    ah = np.zeros(1 << 16, np.int64); bh = np.zeros(1 << 16, np.int64); nsubs = 0; tens = 0
    for t in rs.tensors:
        if t.tensor_type.name != ty or t.name not in byname: continue
        o = byname[t.name]
        if o.tensor_type.name not in FIELDS: continue
        raw = np.asarray(t.data).view(np.uint8).reshape(-1); rawb = np.asarray(o.data).view(np.uint8).reshape(-1)
        ob, owpb, _ = FIELDS[o.tensor_type.name]; nb = raw.size // bs; tens += 1
        if rawb.size // ob * owpb < nb * wpb: continue
        for i0 in range(0, nb, CHUNK):
            i1 = min(nb, i0 + CHUNK); blk = raw[i0 * bs:i1 * bs].reshape(-1, bs)
            q, nsub = codes(blk, ty); sub = wpb // nsub
            vs = gguf.quants.dequantize(raw[i0 * bs:i1 * bs], t.tensor_type).reshape(-1)[:(i1 - i0) * wpb]
            w0 = i0 * wpb; w1 = i1 * wpb
            vb = gguf.quants.dequantize(rawb[w0 // owpb * ob:(w1 + owpb - 1) // owpb * ob], o.tensor_type).reshape(-1)[:w1 - w0]
            qq = q.reshape(-1, sub).astype(np.float32); a_vs = vs.reshape(-1, sub).astype(np.float32); a_vb = vb.reshape(-1, sub).astype(np.float32)
            mq = qq.mean(1, keepdims=True); mv = a_vs.mean(1, keepdims=True); dq = qq - mq
            den = (dq * dq).sum(1, keepdims=True); num = (dq * (a_vs - mv)).sum(1, keepdims=True)
            a = np.where(den > 0, num / np.where(den > 0, den, 1.0), 1.0).astype(np.float32); b = mv - a * mq
            ok = ((np.abs(a * qq + b - a_vs).max(1, keepdims=True) <= 1e-4 * (np.abs(a_vs).max(1, keepdims=True) + 1e-30)) & (np.abs(a) > 0))[:, 0]
            lv = max(int(qq.max()), 1)
            mn = a_vb.min(1, keepdims=True); mx = a_vb.max(1, keepdims=True)
            a_pred = (mx - mn) / lv; b_pred = mn                            # the law the reference alone would suggest
            def q16(x, p):                                                   # relative error of the predicted law as a 16-bit symbol
                r = np.where(np.abs(p) > 0, x / np.where(np.abs(p) > 0, p, 1.0), 0.0)
                return np.clip(np.rint(r * 4096), 0, 65535).astype(np.int64).reshape(-1)
            ah += np.bincount(q16(a[ok], a_pred[ok]), minlength=1 << 16)
            bh += np.bincount(q16(b[ok] - b_pred[ok], np.maximum(np.abs(a[ok]), 1e-30)), minlength=1 << 16)
            nsubs += int(ok.sum())
            pred = np.clip(np.rint(np.where(np.abs(a) > 0, (a_vb - b) / np.where(np.abs(a) > 0, a, 1.0), 0.0)), qq.min(), qq.max())
            r = np.clip((qq - pred).astype(np.int64), -128, 128) + 128
            hist += np.bincount(r[np.repeat(ok, sub).reshape(-1, sub)].reshape(-1), minlength=257)
    n = int(hist.sum())
    if not n or not nsubs: return None
    hb = ent(hist); nsub = wpb // sub
    other = bs - CODEB[ty]                                                   # d, dmin, scales as the file stores them
    law_now = other - 4 if ty in ("Q4_K", "Q5_K") else other - 2             # bytes the predicted law would replace
    law_new = nsub * (ent(ah) + ent(bh)) / 8.0
    codes_new = wpb * hb / 8.0
    print("  %-40s %-5s ref %-5s %11d codes | residual %4.2f bits/code (%.1f%% zero) | codes only: ~%.1f%% of its size | codes + block law (%.2f + %.2f bits per sub-block): ~%.1f%%" % (
        os.path.basename(small), ty, label, n, hb, 100 * hist[128] / n, 100 * (other + codes_new) / bs,
        ent(ah), ent(bh), 100 * (other - law_now + law_new + codes_new) / bs), flush=True)
    return True
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()[:16]
args = [a for a in sys.argv[1:] if not a.startswith("--")]
f16name = next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--f16"), None)
quants = next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--quant"), "")
for spec in args:
    repo, files = spec.split(":"); fs = {}
    for f in files.split(","):
        hits = [x for x in list_repo_files(repo) if x.lower().endswith(f.lower()) and "/" not in x]
        if not hits: print("  %s *%s not found" % (repo, f)); continue
        fs[f] = hf_hub_download(repo, hits[0], cache_dir=DL)
    print("### %s: (a) codes + block law, (b) chained references" % repo, flush=True)
    big = next((p for f, p in fs.items() if "q8" in f.lower()), None)
    mid = next((p for f, p in fs.items() if "q6" in f.lower()), None)
    for f, p in fs.items():
        for ty in ("Q4_K", "Q5_K", "Q6_K"):
            for ref, lab in ((big, "Q8_0"), (mid, "Q6_K")):
                if ref is None or ref == p: continue
                try: part_a_b(p, ref, ty, lab)
                except Exception as e: print("     %s %s vs %s failed: %r" % (os.path.basename(p), ty, lab, e), flush=True)
    if f16name:
        print("### %s: (c) can the published quant be reproduced from the repo's own F16?" % repo, flush=True)
        hits = [x for x in list_repo_files(repo) if x.lower().endswith(f16name.lower()) and "/" not in x]
        if not hits: print("  no *%s in the repo" % f16name)
        else:
            src = hf_hub_download(repo, hits[0], cache_dir=DL)
            print("  F16 source: %s (%.0f MB)" % (hits[0], os.path.getsize(src) / 1e6))
            for qn in [q for q in quants.split(",") if q]:
                key = qn.lower().replace("_", "")
                tgt = next((p for f, p in fs.items() if key in f.lower().replace("_", "").replace("-", "")), None)
                if tgt is None: print("  %s: published file not among the downloads" % qn); continue
                out = "/tmp/req.gguf"
                r = subprocess.run("%s/llama-quantize %s %s %s 4" % (B, src, out, qn), shell=True, capture_output=True, text=True)
                if not os.path.exists(out): print("  %s: llama-quantize failed: %s" % (qn, (r.stdout + r.stderr)[-200:].replace("\n", " "))); continue
                same = sha(out) == sha(tgt); sz = (os.path.getsize(out), os.path.getsize(tgt))
                print("  %-10s re-quantised %.0f MB vs published %.0f MB | byte-identical: %s%s" % (
                    qn, sz[0] / 1e6, sz[1] / 1e6, same, "" if same else " -> NOT a plain function of the F16 (importance matrix, or another quantiser version)"), flush=True)
                os.remove(out)
    shutil.rmtree(DL, ignore_errors=True)
print("REPO DONE")
