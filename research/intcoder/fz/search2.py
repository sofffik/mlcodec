"""which fused operations reproduce the real laws best, per type, through the package's own gq_lawpred_w (mask fz)"""
import sys
import numpy as np
from mlcodec import _ggufq as C
IM = np.load("C:/tmp/iqdata/imatrix_coder05.npz")
def load(ty, ks):
    z = np.load("C:/tmp/iqdata/K_%s.npz" % ty); X = []; Q = []; A = []
    for k in ks:
        name = str(z["names"][k]); blk = np.ascontiguousarray(z["b%d" % k]); x = np.ascontiguousarray(z["x%d" % k]); n = len(blk); cols = int(z["cols"][k])
        X.append(x); Q.append(IM[name].astype(np.float32)[np.arange(n * 256) % cols].reshape(n, 256)); A.append(C.lawget(ty, blk))
    return ty, np.ascontiguousarray(np.concatenate(X)), np.ascontiguousarray(np.concatenate(Q)), np.concatenate(A)
def score(data, mask):
    ty, x, q, act = data; pr = C.lawpred_w(ty, x, q, threads=8, fz=mask)[0]; return int((pr == act).all(1).sum()), len(x)
for ty, bits, starts in (("Q4_K", [], [C.FZ_GCC]), ("Q5_K", [], [C.FZ_GCC]),
                         ("Q6_K", [48, 49, 50, 51, 52, 53, 54, 58], [0, sum(1 << b for b in (48, 49, 50, 51, 52, 53, 54, 58))]),
                         ("Q3_K", [0, 1, 48, 49, 50, 51, 52, 53, 54, 55], [0, sum(1 << b for b in (0, 1, 48, 49, 50, 51, 52, 53, 54, 55))])):
    train = load(ty, (0, 1)); test = load(ty, (2, 3)); res = []
    for st in starts:
        best = st; bs, n = score(train, best); s0 = bs
        for p in range(4):
            ch = False
            for b in bits:
                m = best ^ (1 << b); sc, _ = score(train, m)
                if sc > bs: best, bs, ch = m, sc, True
            if not ch: break
        t, tn = score(test, best); res.append((bs, best, s0, t, tn))
    bs, best, s0, t, tn = max(res)
    z0, n = score(train, 0); zt, _ = score(test, 0)
    print("FZ %s: no fusion %.3f %% (held-out %.3f %%) | best mask %d (sites %s): train %.3f %%, held-out tensors %.3f %%" % (ty, 100 * z0 / n, 100 * zt / tn, best, [b for b in range(64) if best >> b & 1], 100 * bs / n, 100 * t / tn), flush=True)
