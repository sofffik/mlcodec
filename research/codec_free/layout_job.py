"""Where her layout discovery + MDL selector would apply in the codec: quant types the parser does not know.
Ternary-Bonsai holds the same model in three fork-specific types (ids 42, 142, 143); two of those files cost 82 % and
98 % today because nothing predicts them. Question: are the same-named tensors of the three files the SAME ternary
values in different packings? A small library of layouts (block length found from the data, header at the start or the
end, 2-bit fields in either order, base-3 digits in either order), every pair of files compared under every pair of
layouts with the best relabelling of the symbols; the hypothesis with the shortest description wins.
PREDICTION_tok_layout.md."""
import itertools, mmap, os, sys
import numpy as np
from huggingface_hub import hf_hub_download
from mlcodec.gguf_parse import parse

REPO = "prism-ml/Ternary-Bonsai-2-9B-gguf"
FILES = ["Ternary-Bonsai-2-9B-Q2_0.gguf", "Ternary-Bonsai-2-9B-PQ2_0.gguf", "Ternary-Bonsai-2-9B-PTQ1_0.gguf"]
WORK = os.environ.get("WORK", "/mnt/work"); NB = 20000


def ent(c):
    c = c[c > 0].astype(np.float64); p = c / c.sum(); return float(-(p * np.log2(p)).sum())


def periods(raw, nbytes, n):
    """block lengths P that divide the tensor and give a whole number of weights a block, ranked by how different the byte columns look"""
    out = []
    for P in range(2, 600):
        if nbytes % P or (n * P) % nbytes: continue
        wpb = n * P // nbytes
        if wpb < 4: continue
        m = min(len(raw) // P, 4096)
        if m < 64: continue
        a = raw[:m * P].reshape(m, P); e = np.array([ent(np.bincount(a[:, j], minlength=256)) for j in range(P)])
        out.append((float(e.max() - e.min()), P, wpb, e))
    return sorted(out, key=lambda t: -t[0])[:3]


def layouts(blocks, P, wpb):
    """every layout of the library that is consistent with P bytes and wpb weights a block -> {name: symbols (blocks, wpb)}"""
    res = {}
    for name, per, cb in (("2-bit", 4, -(-wpb // 4)), ("base-3", 5, -(-wpb // 5))):
        h = P - cb
        if h < 0: continue
        for where in ("header first", "header last"):
            codes = blocks[:, h:] if where == "header first" else blocks[:, :cb]
            for order in ("low digit first", "high digit first"):
                ks = range(per) if order == "low digit first" else range(per - 1, -1, -1)
                if name == "2-bit": s = np.stack([(codes >> (2 * k)) & 3 for k in ks], axis=2)
                else:
                    c = codes.astype(np.int32); s = np.stack([np.where(c < 243, (c // 3 ** k) % 3, 3) for k in ks], axis=2)
                res["%s, %d header bytes, %s, %s" % (name, h, where, order)] = s.reshape(len(blocks), -1)[:, :wpb].astype(np.uint8)
    return res


def best_map(a, b):
    """best relabelling of b's symbols onto a's: share of equal symbols, and the bits per weight b still costs given a"""
    t = np.bincount(a.ravel().astype(np.int64) * 4 + b.ravel(), minlength=16).reshape(4, 4).astype(np.float64)
    best = max(sum(t[i, p[i]] for i in range(4)) for p in itertools.permutations(range(4))) / t.sum()
    cond = sum(ent(t[i]) * t[i].sum() for i in range(4)) / t.sum()
    return best, cond


def main():
    paths = [hf_hub_download(REPO, f, local_dir=os.path.join(WORK, "dll")) for f in FILES]; T = []; mms = []
    for p in paths:
        fh = open(p, "rb"); mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ); mms.append(mm); T.append({t[0]: t for t in parse(mm)["tensors"]})
    common = sorted(set(T[0]) & set(T[1]) & set(T[2]), key=lambda k: -T[0][k][4])
    print("tensors: %s | common to the three files: %d" % (" / ".join(str(len(t)) for t in T), len(common)))
    types = {}
    for i, t in enumerate(T):
        for v in t.values(): types.setdefault((i, v[1]), [0, 0]); types[(i, v[1])][0] += 1; types[(i, v[1])][1] += v[4]
    for (i, ty), (c, b) in sorted(types.items()): print("   %-36s type %-6s %4d tensors %8.1f MB" % (FILES[i], ty, c, b / 1e6))
    pick = [k for k in common if all(T[i][k][1] not in ("F32", "F16", "BF16") for i in range(3))][:3]
    tot = {}
    for name in pick:
        print("TENSOR %s" % name); sym = []
        for i in range(3):
            _, ty, n, off, nb = T[i][name][:5]; raw = np.frombuffer(mms[i], np.uint8, min(nb, 600 * NB), off)
            pr = periods(raw, nb, n)
            print("   %-34s type %-5s %d weights, %d bytes = %.3f bits a weight | block length candidates (bytes: weights, column-entropy spread): %s"
                  % (FILES[i], ty, n, nb, 8.0 * nb / n, "; ".join("%d: %d, %.2f" % (P, w, s) for s, P, w, _ in pr) or "none"))
            if not pr: sym.append({}); continue
            s, P, wpb, e = pr[0]; m = min(len(raw) // P, NB); blocks = raw[:m * P].reshape(m, P)
            print("      first block: %s" % blocks[0].tobytes().hex()[:200]); print("      column entropy, first 6 and last 6 bytes of the block: %s ... %s" % (" ".join("%.1f" % x for x in e[:6]), " ".join("%.1f" % x for x in e[-6:])))
            sym.append({k: (v, wpb) for k, v in layouts(blocks, P, wpb).items()})
        for i, j in ((0, 1), (0, 2), (1, 2)):
            best = None
            for ka, (a, wa) in sym[i].items():
                for kb, (b, wb) in sym[j].items():
                    n = min(a.size, b.size)
                    if n < 100000: continue
                    r, cond = best_map(a.ravel()[:n], b.ravel()[:n])
                    if best is None or cond < best[1]: best = (r, cond, ka, kb, n)
            if best is None: print("   %s vs %s: no layout pair to compare" % (FILES[i][18:-5], FILES[j][18:-5])); continue
            print("   PAIR %s vs %s: best hypothesis equal symbols %.4f, second file costs %.4f bits a weight given the first (%d weights) | %s <-> %s" % (FILES[i][18:-5], FILES[j][18:-5], best[0], best[1], best[4], best[2], best[3]), flush=True)
            tot.setdefault((i, j), []).append(best[0])
    for (i, j), v in tot.items(): print("SUMMARY %s vs %s: equal symbols under the best layout, per tensor: %s" % (FILES[i][18:-5], FILES[j][18:-5], " ".join("%.4f" % x for x in v)))
    print("LAYOUT DONE", flush=True)


if __name__ == "__main__":
    main()
