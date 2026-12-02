import sys, time, zlib, collections
import numpy as np
sys.path.insert(0, "C:/tmp/mlcodec-pkg")
import mlcodec.ints as I
a = np.load("C:/tmp/ckpt-pub/intcoder/tok_local.npy").astype(np.int64)
t = time.perf_counter(); blob = I.encode(a); te = time.perf_counter() - t
print("tokens %d | %.3f bits a token | encode %.1f MB/s" % (a.size, 8 * len(blob) / a.size, a.nbytes / 1e6 / te))
for th in (None, 1):
    best = 9
    for _ in range(5):
        t = time.perf_counter(); b = I.decode(blob, a.dtype, a.shape, threads=th); best = min(best, time.perf_counter() - t)
    assert np.array_equal(a, b); print("decode threads=%s: %.1f ms = %.0f MB/s" % (th, 1e3 * best, a.nbytes / 1e6 / best))
T = collections.Counter(); real = I._load()
class P:
    def __getattr__(s, k):
        f = getattr(real, k)
        def w(*x):
            t = time.perf_counter(); r = f(*x); T[k + ("/%d bytes a value" % x[-1] if k == "fdli_decode" else "")] += time.perf_counter() - t; return r
        return w
I._load = lambda: P()
crc = zlib.crc32
def tcrc(x): t = time.perf_counter(); r = crc(x); T["crc32"] += time.perf_counter() - t; return r
I.zlib = type("Z", (), {"crc32": staticmethod(tcrc)})
t = time.perf_counter(); b = I.decode(blob, a.dtype, a.shape, threads=1); tot = time.perf_counter() - t
for k, v in T.most_common(): print("  %-34s %6.1f ms  %4.1f %%" % (k, 1e3 * v, 100 * v / tot))
print("  %-34s %6.1f ms  %4.1f %%" % ("everything else (numpy, Python)", 1e3 * (tot - sum(T.values())), 100 * (tot - sum(T.values())) / tot))
