"""the law of IQ4_NL / IQ4_XS blocks: plain path, matrix path with each build mask, and a search over the sites of this routine.
usage: iq4probe.py <fixture.npz> [imatrix.npz]"""
import sys
import numpy as np
from mlcodec import _ggufq as C
z = np.load(sys.argv[1]); IM = np.load(sys.argv[2]) if len(sys.argv) > 2 else None; ty = str(z["ty"]); bs, wpb, nc = C.info(ty)
X = []; Q = []; A = []
for k in range(len(z["names"])):
    name = str(z["names"][k]); blk = np.ascontiguousarray(z["b%d" % k]); x = np.ascontiguousarray(z["x%d" % k]); n = len(blk); cols = int(z["cols"][k]) if "cols" in z.files else 0
    X.append(x); A.append(C.lawget(ty, blk))
    if IM is not None and name in IM.files and len(IM[name]) == cols: Q.append(IM[name].astype(np.float32)[np.arange(n * wpb) % cols].reshape(n, wpb))
x = np.ascontiguousarray(np.concatenate(X)); act = np.concatenate(A); q = np.ascontiguousarray(np.concatenate(Q)) if len(Q) == len(X) else None; n = len(x); h = n // 2
ex = lambda pr, a, b: 100.0 * int((pr[a:b] == act[a:b]).all(1).sum()) / (b - a)
pr = C.lawpred(ty, x, 8); s = "IQ4 %s %s, %d blocks: plain path: whole law exact %.3f %%, d exact %.3f %%" % (sys.argv[1].split("/")[-1][:1], ty, n, ex(pr, 0, n), 100.0 * (pr[:, 0] == act[:, 0]).mean())
if q is not None:
    sc = lambda m, a=0, b=n: ex(C.lawpred_w(ty, x[a:b], q[a:b], threads=8, fz=m)[0], 0, b - a) if (a, b) == (0, n) else 100.0 * int((C.lawpred_w(ty, x[a:b], q[a:b], threads=8, fz=m)[0] == act[a:b]).all(1).sum()) / (b - a)
    s += " | matrix path: no fusion %.3f %%, mask A %.3f %%, mask B %.3f %%" % (sc(0), sc(C.FZ_GCC), sc(C.FZ_GCC_B))
    best = C.FZ_GCC; bsc = sc(best, 0, h)
    for p_ in range(3):
        ch = False
        for b in (0, 1, 59, 60, 61):
            m = best ^ (1 << b); v = sc(m, 0, h)
            if v > bsc: best, bsc, ch = m, v, True
        if not ch: break
    s += " | search from mask A on the first half: %.3f %% (second half %.3f %%), sites changed %s" % (bsc, sc(best, h, n), [("+%d" if best >> b & 1 else "-%d") % b for b in range(64) if (best ^ C.FZ_GCC) >> b & 1] or "none")
print(s, flush=True)
