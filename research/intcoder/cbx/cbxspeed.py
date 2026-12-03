"""one-thread speed of the exact re-quantiser, and a checksum of its output (must not depend on the build)"""
import os, sys, time, zlib
import numpy as np
from mlcodec import _ggufq as C
out = []
for ty in ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S"):
    z = np.load("C:/tmp/iqdata/M_%s.npz" % ty); IM = np.load("C:/tmp/iqdata/imatrix_coder05.npz"); name = str(z["names"][0]); cols = int(z["cols"][0]); n = 4096
    x = np.ascontiguousarray(z["x0"].reshape(-1)[:n * 256].reshape(n, 256)); q = np.ascontiguousarray(IM[name].astype(np.float32)[np.arange(n * 256) % cols].reshape(n, 256))
    C.requant(ty, x[:8], q[:8], 1, C.FZ_GCC, C.GZ_ALL); best = 1e9
    for _ in range(3):
        t = time.perf_counter(); p = C.requant(ty, x, q, 1, C.FZ_GCC, C.GZ_ALL); best = min(best, time.perf_counter() - t)
    out.append("%s %.2f MB/s (crc %08x)" % (ty, p.nbytes / 1e6 / best, zlib.crc32(p.tobytes())))
print("SPEED1 %s | " % sys.argv[1] + " | ".join(out))
