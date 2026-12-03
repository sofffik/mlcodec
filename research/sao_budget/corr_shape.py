"""sao corrections: histogram, mean by decile of the whole number, and the cost of magnitude and spectral type coded together
(adaptive code lengths, which a real coder reaches). usage: python corr_shape.py <sao file>"""
import os, sys, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from mlcodec import rules
b = open(sys.argv[1], "rb").read()
dt = np.dtype([("ra", "<f8"), ("dec", "<f8"), ("sp", "S2"), ("mag", "<i2"), ("pra", "<f4"), ("pdec", "<f4")]); r = np.frombuffer(b[28:], dt); N = len(r)
for f in ("ra", "dec"):
    d = rules.detect(np.ascontiguousarray(r[f])); c = d["corr"]; n = d["n"]; v, k = np.unique(c, return_counts=True)
    o = np.argsort(n); dec10 = [float(c[o[i * N // 10:(i + 1) * N // 10]].mean()) for i in range(10)]
    print(f, "histogram", dict(zip(v.tolist(), (k / N).round(3).tolist())), "| mean %.3f std %.3f | mean by decile of n: %s" % (c.mean(), c.std(), np.round(dec10, 2)))
def adaptive(sym, ctx, A):
    """code length in bits of `sym` (0..A-1) coded adaptively (count + 1/2) inside each context"""
    cnt = {}; tot = {}; L = 0.0
    for s, c in zip(sym.tolist(), ctx.tolist()):
        row = cnt.get(c)
        if row is None: row = cnt[c] = {}; tot[c] = 0
        L -= math.log2((row.get(s, 0) + 0.5) / (tot[c] + 0.5 * A)); row[s] = row.get(s, 0) + 1; tot[c] += 1
    return L / len(sym)
sp = np.unique(r["sp"], return_inverse=True)[1]; mg = (r["mag"].astype(np.int64) // 10); mg = mg - mg.min(); z = np.zeros(N, np.int64)
print("adaptive code length, bits a record: magnitude alone %.3f, spectral type alone %.3f | magnitude given spectral type %.3f | spectral type given magnitude %.3f | spectral type given the previous star's %.3f"
      % (adaptive(mg, z, mg.max() + 1), adaptive(sp, z, sp.max() + 1), adaptive(mg, sp, mg.max() + 1), adaptive(sp, mg, sp.max() + 1), adaptive(sp[1:], sp[:-1], sp.max() + 1)))
d1 = rules.detect(np.ascontiguousarray(r["pra"]))["n"]; d2 = rules.detect(np.ascontiguousarray(r["pdec"]))["n"]
q = lambda x: np.clip(np.sign(x) * np.log2(np.abs(x) + 1).astype(int), -8, 8) + 8
print("proper motion RA alone %.3f, given the size class of proper motion Dec %.3f, given magnitude class %.3f" % (adaptive(d1 - d1.min(), z, int(d1.max() - d1.min()) + 1), adaptive(d1 - d1.min(), q(d2), int(d1.max() - d1.min()) + 1), adaptive(d1 - d1.min(), mg // 10, int(d1.max() - d1.min()) + 1)))
