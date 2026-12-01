"""How much of the lost size comes back with a few code tables instead of one?
Classes are put into G groups by how far their scale sits from the power of two used for k (the fractional part of the
mean bit length); each group gets its own prefix table. G = 1 is the current planes layout."""
import sys, heapq
import numpy as np
T, R = sys.argv[1], sys.argv[2]; B = 1 << 20; MAXB = int(sys.argv[3]) if len(sys.argv) > 3 else 40
t = np.fromfile(T, "<u2"); r = np.fromfile(R, "<u2")
def ordv(u):
    u = u.astype(np.int32); return np.where(u & 0x8000, -(u & 0x7FFF) - 1, u)
def huff_bits(h, limit=11):
    c = [(int(x), i) for i, x in enumerate(h) if x]
    if len(c) < 2: return int(sum(h))
    heap = list(c); heapq.heapify(heap); nid = 1 << 20; par = {}
    while len(heap) > 1:
        a = heapq.heappop(heap); b = heapq.heappop(heap); nid += 1; par[a[1]] = nid; par[b[1]] = nid; heapq.heappush(heap, (a[0] + b[0], nid))
    bits = 0
    for x, i in c:
        d = 0; p = i
        while p in par: p = par[p]; d += 1
        bits += x * min(max(d, 1), limit) + (x * 2 if d > limit else 0)
    return bits + 8 * (1 + 2 * len(c))                       # sparse table header: symbol and length per used symbol
GS = (1, 4, 6, 9, 17, 34, 256); tot = {g: 0.0 for g in GS}; nblk = 0; N = 0
for b0 in list(range(0, len(t), B))[:MAXB]:
    tb = t[b0:b0 + B]; rb = r[b0:b0 + B]; d = ordv(tb) - ordv(rb); z = ((d << 1) ^ (d >> 31)).astype(np.int64); e = ((rb >> 7) & 0xFF).astype(np.int64); n = len(z); N += n
    L = np.where(z > 0, np.floor(np.log2(np.maximum(z, 1))) + 1, 0).astype(np.float64)
    s = np.bincount(e[::16], weights=L[::16], minlength=256); c = np.bincount(e[::16], minlength=256); gm = L[::16].mean()
    mean = np.where(c >= 8, s / np.maximum(c, 1), gm)
    best = None
    for SHIFT in (1, 2):
        k = np.clip(np.floor(mean + 0.5).astype(np.int64) - SHIFT, 0, 16); frac = mean - SHIFT - k          # in [-0.5, 0.5)
        kv = k[e]; q = np.minimum(z >> kv, 255); esc = int((q == 255).sum()); base = int(kv.sum()) + 32 * esc + 256 * 8
        res = {}
        for G in GS:
            if G == 256: grp = np.arange(256)
            elif G == 17: grp = k.copy()
            elif G == 34: grp = k * 2 + (frac >= 0)
            elif G == 6: grp = np.minimum(k // 3, 5)
            elif G == 9: grp = np.minimum(k // 2, 8)
            else: grp = np.clip(np.floor((frac + 0.5) * G).astype(np.int64), 0, G - 1)
            gv = grp[e]; hq = np.bincount(gv * 256 + q, minlength=256 * 256).reshape(256, 256)
            res[G] = base + sum(huff_bits(hq[g]) for g in range(256) if hq[g].sum())
        if best is None or res[1] < best[1]: best = res
    for G in GS: tot[G] += best[G]
for G in GS: print("%-34s %.2f%% of raw (%.3f bits per value)" % ({1: "1 table", 4: "4 tables by scale remainder", 6: "tables by k // 3 (up to 6)", 9: "tables by k // 2 (up to 9)", 17: "one table per k (up to 17)", 34: "per k and half-step (up to 34)", 256: "one table per class"}[G], 100 * tot[G] / (16.0 * N), tot[G] / N))
