import os, sys
import numpy as np
from mlcodec import _ggufq as C, gguf_repo as G
imx = "C:/tmp/iqdata/imatrix_un.npz"; IM = np.load(imx)
for ty, doff in (("IQ2_S", 2), ("IQ3_S", 2), ("IQ3_XXS", 2)):
    z = np.load("C:/tmp/iqdata/%s.npz" % ty); X = []; Q = []; B = []; T = []
    for k in range(len(z["names"])):
        name = str(z["names"][k]); cols = int(IM[name].size); rows = z["x%d" % k].size // cols; nb = rows * cols // 256
        X.append(z["x%d" % k].reshape(-1)[:nb * 256].reshape(nb, 256)); B.append(z["b%d" % k][:nb]); Q.append(IM[name].astype(np.float32)[np.arange(nb * 256) % cols].reshape(nb, 256)); T.append(np.full(nb, k))
    x = np.concatenate(X); act = np.concatenate(B); q = np.concatenate(Q); tn = np.concatenate(T); p = C.requant(ty, x, q, None, 0, 0); bad = ~(p == act).all(1)
    dd = (p[:, :2] != act[:, :2]).any(1); rest = (p[:, 2:] != act[:, 2:]).any(1); dv = p[:, :2].copy().view(np.uint16)[:, 0].astype(int) - act[:, :2].copy().view(np.uint16)[:, 0].astype(int)
    nbytes = (p != act).sum(1)[bad]
    print("UND %s: %d missed | only d differs %d | d and more %d | d equal, other bytes %d | d difference (fp16 steps) %s | bytes differing in a missed block: median %d, max %d | missed by tensor %s | float file used for the fixture: %s"
          % (ty, bad.sum(), (dd & ~rest).sum(), (dd & rest).sum(), (~dd & rest).sum(), dict(zip(*np.unique(np.clip(dv[dd], -3, 3), return_counts=True))), np.median(nbytes), nbytes.max(), np.bincount(tn[bad], minlength=4), str(z["ref"]) if "ref" in z.files else "?"))
    # where in the tensor are the missed blocks? (rows of the matrix: block index modulo the row length in blocks)
    cols = int(IM[str(z["names"][0])].size); bi = np.flatnonzero(bad[:len(X[0])]); print("UND    first tensor: row length %d weights; missed blocks at column-block %s" % (cols, np.bincount((bi * 256 % cols) // 256, minlength=cols // 256)[:16]))
