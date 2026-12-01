"""Shorten the tail of the quotient alphabet: quotients >= E go to the side list. Exact cost with optimal 11-bit-limited
code lengths (package-merge), k from a 1/16 sample, for shift 1 and 2, with one table and with one table per k."""
import sys
import numpy as np
T, R = sys.argv[1], sys.argv[2]; B = 1 << 20; MAXB = int(sys.argv[3]); LIM = 11
t = np.fromfile(T, "<u2"); r = np.fromfile(R, "<u2")
def ordv(u):
    u = u.astype(np.int32); return np.where(u & 0x8000, -(u & 0x7FFF) - 1, u)
def pm_bits(h, L=LIM):
    """total bits of an optimal length-limited prefix code; plus a sparse table header"""
    w = sorted((int(x), i) for i, x in enumerate(h) if x); n = len(w)
    if n == 0: return 0
    if n == 1: return w[0][0] + 24
    leaves = [(x, (i,)) for x, i in w]; prev = []
    for _ in range(L):
        merged = sorted(leaves + prev, key=lambda a: a[0]); prev = [(merged[2 * j][0] + merged[2 * j + 1][0], merged[2 * j][1] + merged[2 * j + 1][1]) for j in range(len(merged) // 2)]
    ln = {}
    for x, syms in merged[:2 * n - 2]:
        for s in syms: ln[s] = ln.get(s, 0) + 1
    return sum(h[s] * l for s, l in ln.items()) + 8 * (1 + 2 * n)
ES = (255, 96, 64, 48, 32, 24); res = {}; N = 0
for b0 in list(range(0, len(t), B))[:MAXB]:
    tb = t[b0:b0 + B]; rb = r[b0:b0 + B]; d = ordv(tb) - ordv(rb); z = ((d << 1) ^ (d >> 31)).astype(np.int64); e = ((rb >> 7) & 0xFF).astype(np.int64); n = len(z); N += n
    L = np.where(z > 0, np.floor(np.log2(np.maximum(z, 1))) + 1, 0).astype(np.float64)
    s = np.bincount(e[::16], weights=L[::16], minlength=256); c = np.bincount(e[::16], minlength=256); gm = L[::16].mean(); mean = np.where(c >= 8, s / np.maximum(c, 1), gm)
    for SHIFT in (0, 1, 2):
        k = np.clip(np.floor(mean + 0.5).astype(np.int64) - SHIFT, 0, 16); kv = k[e]; q0 = z >> kv; rawbits = int(kv.sum()) + 256 * 8
        for E in ES:
            q = np.minimum(q0, E); esc = int((q == E).sum())
            one = rawbits + 32 * esc + pm_bits(np.bincount(q, minlength=256))
            hq = np.bincount(kv * 256 + q, minlength=17 * 256).reshape(17, 256); perk = rawbits + 32 * esc + sum(pm_bits(hq[g]) for g in range(17) if hq[g].sum())
            a = res.setdefault((SHIFT, E), [0, 0, 0]); a[0] += one; a[1] += perk; a[2] += esc
print("%-28s %s" % ("", "   ".join("E=%-3d" % E for E in ES)))
for SHIFT in (0, 1, 2):
    print("%-28s %s" % ("shift %d, one table" % SHIFT, "  ".join("%5.2f%%" % (100 * res[(SHIFT, E)][0] / (16.0 * N)) for E in ES)))
    print("%-28s %s" % ("shift %d, a table per k" % SHIFT, "  ".join("%5.2f%%" % (100 * res[(SHIFT, E)][1] / (16.0 * N)) for E in ES)))
    print("%-28s %s" % ("   side-list share", "  ".join("%5.2f%%" % (100.0 * res[(SHIFT, E)][2] / N) for E in ES)))
