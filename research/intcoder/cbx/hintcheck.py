"""The package's rebuild hint (_ggufq.requant_h) on real blocks: same bytes as requant()? speed on 8 threads? size?"""
import time, zstandard
import numpy as np
from mlcodec import _ggufq as C
IM = np.load("C:/tmp/iqdata/imatrix_coder05.npz")
for ty in C.HINT:
    z = np.load("C:/tmp/iqdata/M_%s.npz" % ty); X = []; Q = []; B = []
    for k in range(len(z["names"])):
        name = str(z["names"][k]); cols = int(z["cols"][k]); xx = z["x%d" % k].reshape(-1); nb = xx.size // 256
        X.append(xx[:nb * 256].reshape(nb, 256)); Q.append(IM[name].astype(np.float32)[np.arange(nb * 256) % cols].reshape(nb, 256)); B.append(z["b%d" % k][:nb])
    x = np.ascontiguousarray(np.concatenate(X), np.float32); q = np.ascontiguousarray(np.concatenate(Q)); act = np.concatenate(B); n = len(x); bs = act.shape[1]
    fz, gz = C.CBX_TRY[0]; t = time.perf_counter(); p0 = C.requant(ty, x, q, None, fz, gz); t0 = time.perf_counter() - t
    t = time.perf_counter(); p1, h = C.requant_h(ty, x, q, None, fz, gz); t1 = time.perf_counter() - t
    t = time.perf_counter(); p2, _ = C.requant_h(ty, x, q, None, fz, gz, hint=h); t2 = time.perf_counter() - t
    zh = len(zstandard.ZstdCompressor(level=19).compress(h.tobytes()))
    print("HC %-8s %6d blocks | recording = requant %s, hinted = requant %s, = file %.3f %% | requant %.1f MB/s, recording %.1f, hinted %.1f (%.1fx) | hint %.1f %% of the tensor (zstd 19)"
          % (ty, n, bool((p1 == p0).all()), bool((p2 == p0).all()), 100.0 * (p0 == act).all(1).mean(), n * bs / 1e6 / t0, n * bs / 1e6 / t1, n * bs / 1e6 / t2, t0 / t2, 100.0 * zh / (n * bs)), flush=True)
