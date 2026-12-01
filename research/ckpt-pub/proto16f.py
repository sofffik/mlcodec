"""One shared table, but classes are fitted to it: after a first table from the mean-based k, every class moves its k by
-1 / 0 / +1 to whatever is cheapest under that table (on the 1/16 sample), then the table is rebuilt. Side-list entries
cost 17 bits. Compared with a table per k (11-bit and 9-bit code limit)."""
import sys
import numpy as np
T, R = sys.argv[1], sys.argv[2]; B = 1 << 20; MAXB = int(sys.argv[3]); SIDE = 17
t = np.fromfile(T, "<u2"); r = np.fromfile(R, "<u2")
def ordv(u):
    u = u.astype(np.int32); return np.where(u & 0x8000, -(u & 0x7FFF) - 1, u)
def pm_len(h, L=11):
    w = sorted((int(x), i) for i, x in enumerate(h) if x); n = len(w); ln = np.zeros(len(h), np.int64)
    if n == 0: return ln
    if n == 1: ln[w[0][1]] = 1; return ln
    leaves = [(x, (i,)) for x, i in w]; prev = []
    for _ in range(L):
        merged = sorted(leaves + prev, key=lambda a: a[0]); prev = [(merged[2 * j][0] + merged[2 * j + 1][0], merged[2 * j][1] + merged[2 * j + 1][1]) for j in range(len(merged) // 2)]
    for x, syms in merged[:2 * n - 2]:
        for s in syms: ln[s] += 1
    return ln
def table_bits(h, L=11):
    ln = pm_len(h, L); return int((h * ln).sum()) + 8 * (1 + 2 * int((h > 0).sum()))
E = 64; CONF = [(16, (1, 2), 2), (16, (1,), 2), (16, (1,), 3), (32, (1,), 3), (64, (1,), 3), (64, (2,), 3)]; tot = {}; N = 0
for b0 in list(range(0, len(t), B))[:MAXB]:
    tb = t[b0:b0 + B]; rb = r[b0:b0 + B]; d = ordv(tb) - ordv(rb); z = ((d << 1) ^ (d >> 31)).astype(np.int64); e = ((rb >> 7) & 0xFF).astype(np.int64); n = len(z); N += n
    def full(k):
        kv = k[e]; q = np.minimum(z >> kv, E); return int(kv.sum()) + SIDE * int((q == E).sum()) + 256 * 8 + table_bits(np.bincount(q, minlength=256))
    for ci, (step, shifts, iters) in enumerate(CONF):
        zs = z[::step]; es = e[::step]; L = np.where(zs > 0, np.floor(np.log2(np.maximum(zs, 1))) + 1, 0).astype(np.float64)
        s_ = np.bincount(es, weights=L, minlength=256); c = np.bincount(es, minlength=256); mean = np.where(c >= 8, s_ / np.maximum(c, 1), L.mean()); best = None; bests = None
        for SHIFT in shifts:
            kk = np.clip(np.floor(mean + 0.5).astype(np.int64) - SHIFT, 0, 16)
            for it in range(iters):
                qs = np.minimum(zs >> kk[es], E); ln = pm_len(np.bincount(qs, minlength=256)); ln = np.where(ln > 0, ln, 12); costs = []
                for dlt in (-1, 0, 1):
                    kc = np.clip(kk + dlt, 0, 16); q = np.minimum(zs >> kc[es], E); per = kc[es] + ln[q] + SIDE * (q == E); costs.append(np.bincount(es, weights=per, minlength=256))
                pick = np.argmin(np.stack(costs), axis=0) - 1; kk = np.clip(kk + np.where(c >= 4, pick, 0), 0, 16)
            qs = np.minimum(zs >> kk[es], E); sc = int(kk[es].sum()) + SIDE * int((qs == E).sum()) + table_bits(np.bincount(qs, minlength=256))      # chosen by sample cost, as the coder would
            if bests is None or sc < bests: bests = sc; best = full(kk)
        tot[ci] = tot.get(ci, 0) + best
for ci, (step, shifts, iters) in enumerate(CONF): print("sample 1/%-2d, start shift %-6s, %d fitting rounds: %.2f%%" % (step, "/".join(map(str, shifts)), iters, 100 * tot[ci] / (16.0 * N)))
