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
ES = (255, 96, 64); tot = {}; N = 0
for b0 in list(range(0, len(t), B))[:MAXB]:
    tb = t[b0:b0 + B]; rb = r[b0:b0 + B]; d = ordv(tb) - ordv(rb); z = ((d << 1) ^ (d >> 31)).astype(np.int64); e = ((rb >> 7) & 0xFF).astype(np.int64); n = len(z); N += n
    zs = z[::16]; es = e[::16]; L = np.where(zs > 0, np.floor(np.log2(np.maximum(zs, 1))) + 1, 0).astype(np.float64)
    s = np.bincount(es, weights=L, minlength=256); c = np.bincount(es, minlength=256); mean = np.where(c >= 8, s / np.maximum(c, 1), L.mean())
    for E in ES:
        def full(k, perk=False, lim=11):
            kv = k[e]; q = np.minimum(z >> kv, E); esc = int((q == E).sum()); bits = int(kv.sum()) + SIDE * esc + 256 * 8
            if perk:
                hq = np.bincount(kv * 256 + q, minlength=17 * 256).reshape(17, 256); return bits + sum(table_bits(hq[g], lim) for g in range(17) if hq[g].sum())
            return bits + table_bits(np.bincount(q, minlength=256))
        best_plain = None; best_fit = None; best_pk = None; best_pk9 = None
        for SHIFT in (1, 2):
            k = np.clip(np.floor(mean + 0.5).astype(np.int64) - SHIFT, 0, 16)
            v = full(k); best_plain = v if best_plain is None else min(best_plain, v)
            v = full(k, True); best_pk = v if best_pk is None else min(best_pk, v)
            v = full(k, True, 9); best_pk9 = v if best_pk9 is None else min(best_pk9, v)
            kk = k.copy()
            for it in range(2):                                           # fit classes to the shared table, on the sample
                qs = np.minimum(zs >> kk[es], E); ln = pm_len(np.bincount(qs, minlength=256)); ln = np.where(ln > 0, ln, 12)
                costs = []
                for dlt in (-1, 0, 1):
                    kc = np.clip(kk + dlt, 0, 16); q = np.minimum(zs >> kc[es], E); per = kc[es] + ln[q] + SIDE * (q == E); costs.append(np.bincount(es, weights=per, minlength=256))
                pick = np.argmin(np.stack(costs), axis=0) - 1; kk = np.clip(kk + np.where(c >= 8, pick, 0), 0, 16)
            v = full(kk); best_fit = v if best_fit is None else min(best_fit, v)
        a = tot.setdefault(E, [0, 0, 0, 0]); a[0] += best_plain; a[1] += best_fit; a[2] += best_pk; a[3] += best_pk9
print("%-44s %s" % ("", "   ".join("E=%-3d" % E for E in ES)))
for j, name in enumerate(("one table, k from the mean", "one table, classes fitted to it", "a table per k, 11-bit codes", "a table per k, 9-bit codes")):
    print("%-44s %s" % (name, "  ".join("%5.2f%%" % (100 * tot[E][j] / (16.0 * N)) for E in ES)))
