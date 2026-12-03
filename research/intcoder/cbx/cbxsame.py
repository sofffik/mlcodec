"""the fast neighbour search against the plain one (gz bit 62), byte for byte: real fixtures, then random and degenerate inputs"""
import os, sys, time
import numpy as np
from mlcodec import _ggufq as C, gguf_repo as G
PL = 1 << 62; r = np.random.default_rng(3); tot = 0; bad = 0
for ty in C.CBX:
    z = np.load("C:/tmp/iqdata/M_%s.npz" % ty); IM = np.load("C:/tmp/iqdata/imatrix_coder05.npz"); X = []; Q = []; B = []
    for k in range(len(z["names"])):
        name = str(z["names"][k]); cols = int(z["cols"][k]); rows = z["x%d" % k].size // cols; nb = rows * cols // 256
        X.append(z["x%d" % k].reshape(-1)[:nb * 256].reshape(nb, 256)); B.append(z["b%d" % k][:nb]); Q.append(IM[name].astype(np.float32)[np.arange(nb * 256) % cols].reshape(nb, 256))
    x = G._h16(np.concatenate(X)); act = np.concatenate(B); q = np.concatenate(Q); out = []
    for fz, gz in ((C.FZ_GCC, C.GZ_ALL), (0, 0), (C.FZ_GCC, 0x0aaa)):
        t = time.perf_counter(); a = C.requant(ty, x, q, None, fz, gz); ta = time.perf_counter() - t; t = time.perf_counter(); b = C.requant(ty, x, q, None, fz, gz | PL); tb = time.perf_counter() - t
        d = int((a != b).any(1).sum()); bad += d; tot += len(a); out.append("gz %x: %d blocks differ, %d missed vs the file, %.1f vs %.1f MB/s" % (gz, d, (~(a == act).all(1)).sum(), act.nbytes / 1e6 / ta, act.nbytes / 1e6 / tb))
    print("SAME %-8s real | " % ty + " | ".join(out), flush=True)
    n = 6000; cases = {"gaussian": (r.standard_normal((n, 256)) * 0.02).astype(np.float32), "heavy tails": (r.standard_cauchy((n, 256)) * 0.01).astype(np.float32),
                       "few distinct values": (r.integers(-3, 4, (n, 256)) * 0.0078125).astype(np.float32), "tiny": (r.standard_normal((n, 256)) * 1e-9).astype(np.float32),
                       "huge": (r.standard_normal((n, 256)) * 1e9).astype(np.float32), "sparse": (r.standard_normal((n, 256)) * 0.02 * (r.random((n, 256)) < 0.1)).astype(np.float32)}
    out = []
    for label, xr in cases.items():
        for wl, qr in (("wide weights", np.exp(r.standard_normal((n, 256)) * 3).astype(np.float32)), ("equal weights", np.ones((n, 256), np.float32)), ("some zero weights", (np.exp(r.standard_normal((n, 256))) * (r.random((n, 256)) < 0.7)).astype(np.float32))):
            a = C.requant(ty, xr, qr, None, C.FZ_GCC, C.GZ_ALL); b = C.requant(ty, xr, qr, None, C.FZ_GCC, C.GZ_ALL | PL); d = int((a != b).any(1).sum()); bad += d; tot += n
            if d: out.append("%s / %s: %d DIFFER" % (label, wl, d))
        if ty in C.CBX_STATIC:
            a = C.requant(ty, xr, None, None, 0, 0); b = C.requant(ty, xr, None, None, 0, PL); d = int((a != b).any(1).sum()); bad += d; tot += n
            if d: out.append("%s / no matrix: %d DIFFER" % (label, d))
    print("SAME %-8s random and degenerate inputs (18 sets of %d blocks): %s" % (ty, n, "; ".join(out) or "all equal"), flush=True)
print("SAME total: %d blocks compared, %d differ" % (tot, bad))
