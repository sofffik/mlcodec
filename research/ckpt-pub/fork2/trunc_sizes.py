"""Real float32 weights (OLMo-2 7B slice) with the mantissa shortened to k bits: what does the current mlcodec build
make of them, against the plain count 'entropy of sign and exponent + k bits'? Read-only use of C:\\tmp\\mlcodec-pkg."""
import glob, sys, numpy as np
sys.path.insert(0, "C:/tmp/mlcodec-pkg")
import mlcodec
import os
f = max(glob.glob("C:/tmp/industry/checkpoints/data/olmo7b/*248000*.f32"), key=os.path.getsize)
a = np.fromfile(f, np.float32, 12_000_000)
print("mlcodec", mlcodec.__version__, "| %d real float32 weights from %s" % (a.size, f.split("/")[-1][-40:]))
def keep(x, k):
    u = x.view(np.uint32).astype(np.uint64); sh = 23 - k
    if sh > 0: u = ((u + (1 << (sh - 1))) >> sh) << sh
    return u.astype(np.uint32).view(np.float32)
def ent(x, k):
    top = (x.view(np.uint32) >> 23).astype(np.int64); c = np.bincount(top, minlength=512); p = c[c > 0] / top.size
    return float(-(p * np.log2(p)).sum()) + k
print("%-22s %10s %10s %12s   %s" % ("mantissa bits kept", "fast", "compact", "plain count", "bits per value: fast / plain count"))
for k in (23, 16, 14, 12, 10, 8, 7, 4, 0):
    q = keep(a, k); sizes = []
    for level in (0, 1):
        c = mlcodec.compress(q, level=level); assert mlcodec.decompress(c, q.dtype, q.shape).tobytes() == q.tobytes(); sizes.append(100.0 * len(c) / q.nbytes)
    e = ent(q, k)
    print("%-22d %9.2f%% %9.2f%% %11.2f%%   %5.2f / %5.2f" % (k, sizes[0], sizes[1], 100 * e / 32, sizes[0] * 0.32, e))
