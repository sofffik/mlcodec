"""static files (no matrix): which fused products reproduce the plain search's laws? first half of the blocks trains, second half checks"""
import numpy as np
from mlcodec import _ggufq as C
SITES = {"Q4_K": list(range(2, 19)) + [33, 34, 35], "Q5_K": list(range(2, 19)) + [33, 34, 35], "Q6_K": [48, 49, 50, 51, 52, 53, 54, 58], "Q2_K": list(range(2, 19)) + [34, 35],
         "IQ4_NL": [59, 60], "IQ4_XS": [59, 60, 61]}
for ty in ("Q4_K", "Q5_K", "Q6_K", "IQ4_NL", "IQ4_XS"):
    z = np.load("C:/tmp/iqdata/S_%s.npz" % ty); x = np.ascontiguousarray(np.concatenate([z["x%d" % k] for k in range(4)])); blk = np.ascontiguousarray(np.concatenate([z["b%d" % k] for k in range(4)]))
    perm = np.random.default_rng(0).permutation(len(x)); x = np.ascontiguousarray(x[perm]); act = C.lawget(ty, blk)[perm]; n = len(x); h = n // 2
    sc = lambda m, a, b: 100.0 * int((C.lawpred_fz(ty, x[a:b], 8, fz=m)[0] == act[a:b]).all(1).sum()) / (b - a)
    plain = 100.0 * int((C.lawpred(ty, x, 8) == act).all(1).sum()) / n; res = []
    for st in (0, C.FZ_GCC | 1 << 33 | 1 << 34 | 1 << 35, C.FZ_GCC_B | 1 << 33 | 1 << 34 | 1 << 35):
        best = st; bs = sc(best, 0, h)
        for p_ in range(4):
            ch = False
            for b in SITES[ty]:
                m = best ^ (1 << b); v = sc(m, 0, h)
                if v > bs: best, bs, ch = m, v, True
            if not ch: break
        res.append((bs, best, st))
    bs, best, st = max(res)
    print("REF %s (%d blocks): plain search %.3f %% | fz 0 %.3f %% | mask A+ %.3f %% | mask B+ %.3f %% | best after search: first half %.3f %%, second half %.3f %%; fused sites among this type's: %s"
          % (ty, n, plain, sc(0, 0, n), sc(C.FZ_GCC | 7 << 33, 0, n), sc(C.FZ_GCC_B | 7 << 33, 0, n), bs, sc(best, h, n), [b for b in SITES[ty] if best >> b & 1]), flush=True)
