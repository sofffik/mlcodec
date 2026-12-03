"""IQ4_NL / IQ4_XS: whole blocks from the quantiser port against real files (matrix-made, static, a second uploader)"""
import os, sys, time
import numpy as np
from mlcodec import _ggufq as C, gguf_repo as G
for fx, imx in [a.split(",") for a in sys.argv[1:]]:
    z = np.load(fx); ty = str(z["ty"]); IM = np.load(imx) if imx else None; wpb = 32 if ty == "IQ4_NL" else 256; X = []; Q = []; B = []
    for k in range(len(z["names"])):
        name = str(z["names"][k]); cols = int(z["cols"][k]) if "cols" in z.files else (int(IM[name].size) if IM is not None else 0); b = z["b%d" % k]; nb = len(b); xx = z["x%d" % k].reshape(-1)
        if cols: rows = xx.size // cols; nb = min(nb, rows * cols // wpb)
        X.append(xx[:nb * wpb].reshape(nb, wpb)); B.append(b[:nb])
        if IM is not None: Q.append(IM[name].astype(np.float32)[np.arange(nb * wpb) % cols].reshape(nb, wpb))
    x = np.concatenate(X); act = np.concatenate(B); q = np.concatenate(Q) if Q else None; n = len(x); out = []
    for fz in (C.FZ_GCC, C.FZ_GCC_B, 0):
        t = time.perf_counter(); p = C.requant(ty, x, q, None, fz, 0); dt = time.perf_counter() - t
        out.append("fz %s: %d missed (law bytes %d, codes only %d), through fp16 %d (%.0f MB/s)" % ("A" if fz == C.FZ_GCC else "B" if fz else "none", (~(p == act).all(1)).sum(), (p[:, :(2 if wpb == 32 else 8)] != act[:, :(2 if wpb == 32 else 8)]).any(1).sum(),
                   ((p[:, :(2 if wpb == 32 else 8)] == act[:, :(2 if wpb == 32 else 8)]).all(1) & (p != act).any(1)).sum(), (~(C.requant(ty, G._h16(x), q, None, fz, 0) == act).all(1)).sum(), act.nbytes / 1e6 / dt))
    print("IQ4 %s %s %s, %d blocks | " % (ty, os.path.basename(fx), "matrix" if q is not None else "no matrix", n) + " | ".join(out), flush=True)
