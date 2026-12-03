import os, numpy as np
from mlcodec import _ggufq as C
f = np.float32
z = np.load("C:/tmp/iqdata/M_IQ2_XXS.npz"); IM = np.load("C:/tmp/iqdata/imatrix_coder05.npz"); X = []; Q = []; B = []
for k in range(len(z["names"])):
    name = str(z["names"][k]); cols = int(z["cols"][k]); rows = z["x%d" % k].size // cols; nb = rows * cols // 256
    X.append(z["x%d" % k].reshape(-1)[:nb * 256].reshape(nb, 256)); B.append(z["b%d" % k][:nb]); Q.append(IM[name].astype(np.float32)[np.arange(nb * 256) % cols].reshape(nb, 256))
x = np.concatenate(X); act = np.concatenate(B); q = np.concatenate(Q)
import re
src = open("C:/tmp/mlcodec-pkg/src_c/ggufq_tables.h").read(); m = re.search(r"GQ_IQ2XXS_GRID\[256\]\[8\]\s*=\s*\{(.*?)\};", src, re.S); G = np.array([int(v) for v in re.findall(r"\d+", m.group(1))]).reshape(256, 8)
XG = 2 * np.select([G == 8, G == 25], [0, 1], 2) + 1; on = {tuple(r): i for i, r in enumerate(XG)}
def neigh(pos):
    d = ((XG - pos) ** 2).sum(1); o = np.lexsort((np.arange(256), d)); out = []; d2 = d[o[0]]; nh = 1
    for j in o:
        if d[j] > d2:
            if nh == 2: break
            d2 = d[j]; nh += 1
        out.append(int(j))
    return out, d
for bi, ib, g, ids in ((18454, 1, 3, (145.227142, 155.128983)), (69, 3, 0, (101.112259, 103.410263)), (1839, 3, 2, (164.28,))):
    xb = x[bi, 32 * ib:32 * ib + 32]; qw = q[bi, 32 * ib:32 * ib + 32]; sigma2 = f(np.sum(x[bi].astype(np.float64) ** 2) / 256); w = (qw * np.sqrt(sigma2 + xb * xb)).astype(f); wa = np.sqrt(w).astype(f); xv = np.abs(xb)[8 * g:8 * g + 8]; wg = wa[8 * g:8 * g + 8]
    print("DBG block %d sub %d group %d: |x| %s" % (bi, ib, g, np.round(xv * 1e3, 2)), "sqrt-weights", np.round(wg / wg.max(), 3))
    for idv in ids:
        l = np.clip(np.rint(0.5 * (f(idv) * xv - 1)).astype(int), 0, 2); pos = 2 * l + 1; t = tuple(pos)
        if t in on: print("DBG   id %.3f: rounded point %s is ON the grid, row %d" % (idv, pos, on[t])); continue
        nb, dist = neigh(pos); s = f(1.0) / f(idv); d2 = [(float((wg.astype(np.float64) * (float(s) * XG[j] - xv.astype(np.float64)) ** 2).sum()), j, int(dist[j])) for j in nb]; d2.sort()
        print("DBG   id %.3f: rounded point %s off grid, %d neighbours; best five by weighted distance (d2, row, lattice dist): %s" % (idv, pos, len(nb), [("%.6e" % a, j, c) for a, j, c in d2[:5]]))
