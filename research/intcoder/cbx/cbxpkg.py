"""the package's requant on real fixtures: exact blocks with the reference as is / through fp16; speed"""
import os, sys, time
import numpy as np
from mlcodec import _ggufq as C, gguf_repo as G
for fx in sys.argv[2:]:
    z = np.load(fx); ty = str(z["ty"]) if "ty" in z else os.path.basename(fx).split(".")[0][2:]; IM = np.load(sys.argv[1]) if sys.argv[1] != "-" else None; X = []; Q = []; B = []
    for k in range(len(z["names"])):
        name = str(z["names"][k]); cols = int(z["cols"][k]) if "cols" in z.files else int(IM[name].size); rows = z["x%d" % k].size // cols; nb = rows * cols // 256
        X.append(z["x%d" % k].reshape(-1)[:nb * 256].reshape(nb, 256)); B.append(z["b%d" % k][:nb])
        if IM is not None: Q.append(IM[name].astype(np.float32)[np.arange(nb * 256) % cols].reshape(nb, 256))
    x = np.concatenate(X); act = np.concatenate(B); q = np.concatenate(Q) if Q else None; n = len(x); out = []
    for fz, gz in C.CBX_TRY:
        t = time.perf_counter(); p = C.requant(ty, x, q, None, fz, gz); dt = time.perf_counter() - t; ph = C.requant(ty, G._h16(x), q, None, fz, gz)
        out.append("fz %x gz %x: %d missed, through fp16 %d missed (%.1f MB/s)" % (fz >> 48, gz, (~(p == act).all(1)).sum(), (~(ph == act).all(1)).sum(), act.nbytes / 1e6 / dt))
    print("PKG %s %d blocks | " % (ty, n) + " | ".join(out), flush=True)
