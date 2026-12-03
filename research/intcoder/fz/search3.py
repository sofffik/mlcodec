"""another uploader: does the mask found on mradermacher's files reproduce bartowski's laws? and what does a search from there find?
usage: search3.py <fixture prefix> <imatrix.npz>"""
import sys
import numpy as np
from mlcodec import _ggufq as C
PRE, IMP = sys.argv[1], sys.argv[2]; IM = np.load(IMP)
ALL = {"Q4_K": list(range(0, 33)) + [40, 41], "Q5_K": list(range(0, 33)) + [40, 41], "Q6_K": [48, 49, 50, 51, 52, 53, 54, 58], "Q3_K": [0, 1, 48, 49, 50, 51, 52, 53, 54, 55]}
def load(ty, ks):
    z = np.load("%s%s.npz" % (PRE, ty)); X = []; Q = []; A = []
    for k in ks:
        name = str(z["names"][k]); blk = np.ascontiguousarray(z["b%d" % k]); x = np.ascontiguousarray(z["x%d" % k]); n = len(blk); cols = int(z["cols"][k])
        if name not in IM.files or len(IM[name]) != cols: continue
        X.append(x); Q.append(IM[name].astype(np.float32)[np.arange(n * 256) % cols].reshape(n, 256)); A.append(C.lawget(ty, blk))
    return ty, np.ascontiguousarray(np.concatenate(X)), np.ascontiguousarray(np.concatenate(Q)), np.concatenate(A)
def score(data, mask, plain=False):
    ty, x, q, act = data; pr = C.lawpred(ty, x, 8, keep=True)[0] if plain else C.lawpred_w(ty, x, q, threads=8, fz=mask)[0]; return 100.0 * int((pr == act).all(1).sum()) / len(x)
for ty in ("Q4_K", "Q5_K", "Q6_K", "Q3_K"):
    train = load(ty, (0, 1)); test = load(ty, (2, 3)); best = C.FZ_GCC; bs = score(train, best); s0 = bs
    for p in range(4):
        ch = False
        for b in ALL[ty]:
            m = best ^ (1 << b); sc = score(train, m)
            if sc > bs: best, bs, ch = m, sc, True
        if not ch: break
    diff = [("+%d" if best >> b & 1 else "-%d") % b for b in range(64) if (best ^ C.FZ_GCC) >> b & 1]
    print("FZ3 %s: plain search %.2f %% | matrix, no fusion %.2f %% | matrix, mradermacher's mask %.3f %% (held-out %.3f %%) | after a search from it: %.3f %% (held-out %.3f %%), sites changed: %s"
          % (ty, score(train, 0, True), score(train, 0), s0, score(test, C.FZ_GCC), bs, score(test, best), " ".join(diff) or "none"), flush=True)
