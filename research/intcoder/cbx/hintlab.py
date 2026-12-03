"""LAB measurement of the rebuild hint (mk_hintlab.py): bytes equal to the full search? how much faster? what does the
hint cost? One thread, real blocks. usage: hintlab.py <lab dll>"""
import ctypes, sys, time, zlib
import numpy as np
from mlcodec import _ggufq as C
L = ctypes.CDLL(sys.argv[1]); L.gq_init(); P = ctypes.c_void_p
L.gq_cbx_requant_h.argtypes = [ctypes.c_int, P, ctypes.c_int64, P, ctypes.c_uint64, ctypes.c_uint64, P, P, ctypes.c_int]
n = 4096
for ty in ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S"):
    z = np.load("C:/tmp/iqdata/M_%s.npz" % ty); IM = np.load("C:/tmp/iqdata/imatrix_coder05.npz"); name = str(z["names"][0]); cols = int(z["cols"][0]); bs = C.info(ty)[0]
    x = np.ascontiguousarray(z["x0"].reshape(-1)[:n * 256].reshape(n, 256)); q = np.ascontiguousarray(IM[name].astype(np.float32)[np.arange(n * 256) % cols].reshape(n, 256))
    act = np.ascontiguousarray(z["b0"][:n]); t = C.TID[ty]; L.gq_cbx_prepare(t); nsb = 8 if ty in ("IQ2_XXS", "IQ3_XXS", "IQ3_S") else 16
    full = np.zeros((n, bs), np.uint8); fast = np.zeros((n, bs), np.uint8); hint = np.zeros((n, nsb), np.int8); tf = th = 1e9
    for _ in range(3):
        a = time.perf_counter(); r1 = L.gq_cbx_requant_h(t, x.ctypes.data, n, q.ctypes.data, C.FZ_GCC, C.GZ_ALL, full.ctypes.data, hint.ctypes.data, 1); tf = min(tf, time.perf_counter() - a)
    for _ in range(3):
        a = time.perf_counter(); r2 = L.gq_cbx_requant_h(t, x.ctypes.data, n, q.ctypes.data, C.FZ_GCC, C.GZ_ALL, fast.ctypes.data, hint.ctypes.data, 2); th = min(th, time.perf_counter() - a)
    assert r1 == 0 and r2 == 0
    v, cnt = np.unique(hint, return_counts=True); p = cnt / cnt.sum(); H = float(-(p * np.log2(p)).sum()); zs = len(zlib.compress(hint.tobytes(), 9))
    print("HL %-8s full search %.2f MB/s, with the hint %.2f MB/s: %.1f x | blocks equal to the full search %d of %d, to the real file %d of %d | hint: entropy %.2f bits a sub-block = %.1f %% of the tensor (zlib %.1f %%)"
          % (ty, n * bs / 1e6 / tf, n * bs / 1e6 / th, tf / th, int((fast == full).all(1).sum()), n, int((fast == act).all(1).sum()), n, H, 100 * H * nsb / 8 / bs, 100 * zs / (n * bs)), flush=True)
