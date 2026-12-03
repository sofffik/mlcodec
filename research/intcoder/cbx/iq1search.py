"""IQ1_S / IQ1_M: which fused products reproduce the real blocks? greedy search over the sites of these routines"""
import os, sys, time
import numpy as np
from mlcodec import _ggufq as C, gguf_repo as G
ty = sys.argv[1]; z = np.load("C:/tmp/iqdata/M_%s.npz" % ty); IM = np.load("C:/tmp/iqdata/imatrix_coder05.npz"); X = []; Q = []; B = []
for k in range(len(z["names"])):
    name = str(z["names"][k]); cols = int(z["cols"][k]); rows = z["x%d" % k].size // cols; nb = rows * cols // 256
    X.append(z["x%d" % k].reshape(-1)[:nb * 256].reshape(nb, 256)); B.append(z["b%d" % k][:nb]); Q.append(IM[name].astype(np.float32)[np.arange(nb * 256) % cols].reshape(nb, 256))
x = np.concatenate(X); act = np.concatenate(B); q = np.concatenate(Q); n = int(sys.argv[2]) if len(sys.argv) > 2 else len(x); x = x[:n]; act = act[:n]; q = q[:n]; xh = G._h16(x)
def miss(fz, gz, xr=x): return int((~(C.requant(ty, xr, q, None, fz, gz) == act).all(1)).sum())
t = time.perf_counter(); m0 = miss(0, 0); dt = time.perf_counter() - t
sites = list(range(16, 31)); start = sum(1 << b for b in (16, 17, 19, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30))
print("IQ1 %s %d blocks: no fusion %d missed (%.2f MB/s on 8 threads) | no fusion through fp16 %d | every site fused (first form) %d, with mask A for the shared sites, through fp16 %d" % (ty, n, m0, act.nbytes / 1e6 / dt, miss(0, 0, xh), miss(C.FZ_GCC, start), miss(C.FZ_GCC, start, xh)), flush=True)
best = (miss(C.FZ_GCC, start, xh), start)
for p_ in range(2):
    ch = False
    for b in sites:
        g = best[1] ^ (1 << b)
        if b in (17, 19) and g >> b & 1: g &= ~(1 << (b + 1))
        if b in (18, 20) and g >> b & 1: g &= ~(1 << (b - 1))
        m = miss(C.FZ_GCC, g, xh)
        if m < best[0]: best = (m, g); ch = True; print("IQ1   site %d flipped -> %d missed" % (b, m), flush=True)
    if not ch: break
print("IQ1 %s best: %d of %d blocks missed (%.3f %% exact); sites fused %s" % (ty, best[0], n, 100.0 * (1 - best[0] / n), [b for b in sites if best[1] >> b & 1]))
p = C.requant(ty, xh, q, None, C.FZ_GCC, best[1]); bad = np.flatnonzero(~(p == act).all(1))
if bad.size: print("IQ1   first differing byte positions:", np.bincount(np.argmax(p[bad] != act[bad], 1), minlength=act.shape[1]).nonzero()[0][:24], "| bytes equal %.3f %%" % (100.0 * (p == act).mean()))
