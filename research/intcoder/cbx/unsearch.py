"""which fused products does another uploader's build have? greedy search over the shared and own sites, from two starts"""
import os, sys, time
import numpy as np
from mlcodec import _ggufq as C, gguf_repo as G
imx, fx = sys.argv[1], sys.argv[2]; z = np.load(fx); ty = str(z["ty"]); IM = np.load(imx); X = []; Q = []; B = []
for k in range(len(z["names"])):
    name = str(z["names"][k]); cols = int(z["cols"][k]) if "cols" in z.files else int(IM[name].size); rows = z["x%d" % k].size // cols; nb = rows * cols // 256
    X.append(z["x%d" % k].reshape(-1)[:nb * 256].reshape(nb, 256)); B.append(z["b%d" % k][:nb]); Q.append(IM[name].astype(np.float32)[np.arange(nb * 256) % cols].reshape(nb, 256))
x = np.concatenate(X); act = np.concatenate(B); q = np.concatenate(Q); n = len(x); h = n // 2
def miss(fz, gz, a=0, b=n, xr=x): return int((~(C.requant(ty, xr[a:b], q[a:b], None, fz, gz) == act[a:b]).all(1)).sum())
sites = [("f", b) for b in (0, 1) + (tuple(range(19, 33)) if ty == "IQ2_XXS" else ())] + [("g", b) for b in range(13)]
res = []
for label, fz, gz in (("from no fusion", 0, 0), ("from build A", C.FZ_GCC, 0x1fff)):
    best = miss(fz, gz, 0, h)
    for p_ in range(3):
        ch = False
        for kind, b in sites:
            f2, g2 = (fz ^ (1 << b), gz) if kind == "f" else (fz, gz ^ (1 << b)); m = miss(f2, g2, 0, h)
            if m < best: fz, gz, best, ch = f2, g2, m, True
        if not ch: break
    res.append((miss(fz, gz), fz, gz, label))
    print("UNS %s %s: first half %d missed, all %d of %d missed | shared sites fused %s | own sites fused %s" % (ty, label, best, res[-1][0], n, [b for b in (0, 1) + tuple(range(19, 33)) if fz >> b & 1], [b for b in range(13) if gz >> b & 1]), flush=True)
m, fz, gz, _ = min(res); p = C.requant(ty, x, q, None, fz, gz); bad = np.flatnonzero(~(p == act).all(1))
print("UNS %s best %d missed (%.3f %% exact), fz %x gz %x; through fp16 %d; bytes equal %.4f %%; first differing byte positions %s" % (ty, m, 100.0 * (1 - m / n), fz, gz, miss(fz, gz, xr=G._h16(x)), 100.0 * (p == act).mean(), np.bincount(np.argmax(p[bad] != act[bad], 1), minlength=act.shape[1]).nonzero()[0][:16] if bad.size else []))
