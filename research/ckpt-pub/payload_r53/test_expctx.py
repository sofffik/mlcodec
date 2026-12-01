"""Check 3. Does knowing a neighbour's exponent make a weight's exponent cheaper to code?
Per weight matrix: entropy of the exponent alone, given the weight to the left, given the weight above, given a scale
class of its row and of its column (16 classes each), and given left and above together (16 x 16 clipped classes).
Bits are summed over matrices and turned into file size: (other bits + exponent bits) / bits per weight."""
import json, sys
import numpy as np
def ent(c):
    c = c[c > 0].astype(np.float64); return float(-(c * np.log2(c / c.sum())).sum())
def cond(ctx, e, nctx):
    j = np.bincount(ctx.ravel().astype(np.int64) * 256 + e.ravel(), minlength=nctx * 256).reshape(nctx, 256); return sum(ent(r) for r in j if r.any())
def cls16(x, centre): return np.clip(np.rint((x - centre) * 2).astype(np.int64) + 8, 0, 15)
def study(title, mats, other_bits, wbits):
    names = ("alone", "given left", "given above", "given row and column class", "given left and above"); tot = dict.fromkeys(names, 0.0); N = 0
    for e in mats:
        m, n = e.shape; N += m * n; mode = int(np.bincount(e.ravel(), minlength=256).argmax())
        tot["alone"] += ent(np.bincount(e.ravel(), minlength=256))
        # first column / first row have no neighbour: they are charged the 'alone' rate
        h0 = ent(np.bincount(e.ravel(), minlength=256)) / (m * n)
        tot["given left"] += cond(e[:, :-1], e[:, 1:], 256) + h0 * m
        tot["given above"] += cond(e[:-1, :], e[1:, :], 256) + h0 * n
        rc = cls16(e.mean(axis=1), e.mean()); cc = cls16(e.mean(axis=0), e.mean())
        tot["given row and column class"] += cond((rc[:, None] * 16 + cc[None, :]) + np.zeros_like(e, np.int64), e, 256) + 4.0 * (m + n)        # 4 bits per row and column for the classes
        q = np.clip(e.astype(np.int64) - mode + 8, 0, 15)
        tot["given left and above"] += cond(q[1:, :-1] * 16 + q[:-1, 1:], e[1:, 1:], 256) + h0 * (m + n - 1)
    print("%s: %d matrices, %.0f M weights" % (title, len(mats), N / 1e6))
    for k in names: print("   exponent %-28s %.3f bits per weight  ->  file %.2f%% of raw" % (k, tot[k] / N, 100.0 * (other_bits + tot[k] / N) / wbits))
    sys.stdout.flush()
def load(path, want):
    b = np.fromfile(path, np.uint8); n = int(b[:8].view("<u8")[0]); h = json.loads(bytes(b[8:8 + n])); out = []
    for k, v in sorted(h.items(), key=lambda kv: kv[1]["data_offsets"][0] if kv[0] != "__metadata__" else -1):
        if k == "__metadata__" or v["dtype"] != want or len(v["shape"]) != 2 or v["shape"][0] * v["shape"][1] < 65536: continue
        a, e = v["data_offsets"]
        if 8 + n + e > b.size: continue                          # not wholly inside a partial download
        if want == "BF16": out.append(((b[8 + n + a:8 + n + e].view(np.uint16) >> 7) & 0xFF).astype(np.uint8).reshape(v["shape"]))
        else: out.append(((b[8 + n + a:8 + n + e].view(np.uint32) >> 23) & 0xFF).astype(np.uint8).reshape(v["shape"]))
    return out
for title, path, want, other, wbits in (("SmolLM2-360M (bfloat16)", "s_base.st", "BF16", 8, 16), ("Qwen2.5-0.5B (bfloat16)", "q_base.st", "BF16", 8, 16), ("OLMo-2 7B, part of one shard (float32)", "olmo_part.st", "F32", 24, 32)):
    try: study(title, load(path, want), other, wbits)
    except Exception as e: print("%s: failed %r" % (title, e))
