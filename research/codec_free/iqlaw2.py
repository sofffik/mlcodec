"""second law probe: multiplier predicted as round((c * max|x| / (d f) - a0) / m) given the stored d; d predicted from the
largest sub-block maximum. How stable is c across tensors (can it be one constant a type)? usage: iqlaw2.py <fixture.npz>"""
import sys
import numpy as np
def H(v):
    c = np.unique(np.asarray(v, np.int64).reshape(-1), return_counts=True)[1].astype(np.float64); p = c / c.sum(); return float(-(p * np.log2(p)).sum())
z = np.load(sys.argv[1]); ty = str(z["ty"]); T = []
for k in range(4):
    blk = z["b%d" % k]; x = z["x%d" % k]; n = len(blk); d = blk[:, :2].copy().view(np.float16).astype(np.float32)[:, 0]
    if ty == "IQ2_XXS": l = (blk[:, [9 + 8 * i for i in range(8)]] >> 4).astype(np.int32); f = 0.25; a0 = 0.5; m = 1.0; sw = 32
    elif ty == "IQ3_XXS": l = (blk[:, [69 + 4 * i for i in range(8)]] >> 4).astype(np.int32); f = 0.5; a0 = 0.5; m = 1.0; sw = 32
    elif ty == "IQ2_S": sc = blk[:, 74:82]; l = np.stack([sc & 15, sc >> 4], axis=2).reshape(n, 16).astype(np.int32); f = 0.25; a0 = 0.5; m = 1.0; sw = 16
    elif ty == "IQ3_S": sc = blk[:, 106:110]; l = np.stack([sc & 15, sc >> 4], axis=2).reshape(n, 8).astype(np.int32); f = 1.0; a0 = 1.0; m = 2.0; sw = 32
    M = np.abs(x).reshape(n, 256 // sw, sw).max(-1); db = d[:, None] * (a0 + m * l) * f
    T.append((d, l, M, db, f, a0, m, str(z["names"][k])))
cs = [float(np.median(t[3] / np.maximum(t[2], 1e-30))) for t in T]; c0 = float(np.median(cs))
print("%s: c fitted per tensor %s | one constant for the type: %.5f" % (ty, ", ".join("%.5f" % c for c in cs), c0))
for d, l, M, db, f, a0, m, name in T[:4]:
    s = "   %-22s" % name[:22]
    for nm, c in (("own c", float(np.median(db / np.maximum(M, 1e-30)))), ("type c", c0)):
        p = np.clip(np.rint((c * M / np.maximum(d[:, None] * f, 1e-30) - a0) / m), 0, 15).astype(np.int32)
        dp = (c * M.max(1) / ((a0 + 15 * m) * f)).astype(np.float16); dd = d.astype(np.float16).view(np.int16).astype(np.int32) - dp.view(np.int16).astype(np.int32)
        s += " | %s: multipliers exact %.0f %%, within 1 %.0f %%, residual %.2f bits (raw %.2f); d residual %.2f bits (median |diff| %d)" % (nm, 100 * (p == l).mean(), 100 * (np.abs(p - l) <= 1).mean(), H(l - p), H(l), H(dd), int(np.median(np.abs(dd))))
    # the sub-block of largest max|x| holds the 15?
    am = M.argmax(1); s += " | 15 sits at the largest sub-block: %.0f %%" % (100 * (l[np.arange(len(l)), am] == 15).mean())
    # multipliers relative to that one: no d needed
    p2 = np.clip(np.rint(((a0 + 15 * m) * M / np.maximum(M.max(1, keepdims=True), 1e-30) - a0) / m), 0, 15).astype(np.int32)
    s += " | from the ratio to the largest: exact %.0f %%, residual %.2f bits" % (100 * (p2 == l).mean(), H(l - p2))
    print(s, flush=True)
