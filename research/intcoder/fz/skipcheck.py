import ctypes, os, time, numpy as np
from mlcodec import _ggufq as C
here = os.path.dirname(os.path.abspath(__file__)); OLD = ctypes.CDLL(os.path.join(here, "ggufq_noskip.dll")); OLD.gq_lawpred_w.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p]
IM = np.load("C:/tmp/iqdata/imatrix_coder05.npz"); rng = np.random.default_rng(0)
for ty in ("Q4_K", "Q5_K", "Q2_K"):
    z = np.load("C:/tmp/iqdata/K_%s.npz" % ("Q4_K" if ty == "Q2_K" else ty)); x = np.ascontiguousarray(np.concatenate([z["x%d" % k] for k in range(4)])); n = len(x); nl = C.nlaw(ty)
    qw = np.ascontiguousarray(IM[str(z["names"][0])].astype(np.float32)[np.arange(n * 256) % 4864].reshape(n, 256))
    xr = np.ascontiguousarray(np.concatenate([x[:4096], (rng.standard_normal((4096, 256)) * rng.random((4096, 1)) ** 4).astype(np.float32), np.zeros((64, 256), np.float32)])); qr = np.ascontiguousarray(np.abs(rng.standard_normal(xr.shape)).astype(np.float32) + 1e-3)
    for fz in (0, C.FZ_GCC, C.FZ_GCC | 1 << 40, C.FZ_GCC | 1 << 41):
        a, sa = C.lawpred_w(ty, xr, qr, 1, fz=fz); b = np.empty_like(a); sb = np.empty_like(sa)
        assert OLD.gq_lawpred_w(C.TID[ty], xr.ctypes.data, len(xr), qr.ctypes.data, fz, b.ctypes.data, sb.ctypes.data) == 0
        assert np.array_equal(a, b) and np.array_equal(sa.view(np.uint32), sb.view(np.uint32)), (ty, hex(fz))
    t0 = time.perf_counter(); C.lawpred_w(ty, x, qw, 4, fz=C.FZ_GCC); t1 = time.perf_counter() - t0
    out = np.empty((n, nl), np.uint16); sm = np.empty((n, 32), np.float32); t0 = time.perf_counter(); OLD.gq_lawpred_w(C.TID[ty], x.ctypes.data, n, qw.ctypes.data, C.FZ_GCC, out.ctypes.data, sm.ctypes.data); t2 = time.perf_counter() - t0
    print("SKIP %s: identical laws and sub-block scales bit for bit on real + random + zero blocks, 4 masks | search %.1f s on one thread before, %.1f s on four threads now" % (ty, t2, t1))
