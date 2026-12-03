"""ggml's own quantiser (tag b4100, compiled here) against the port, one thread, the same real blocks.
usage: refspeed.py <dll> <label>   (dll built with or without contraction; without it the bytes must equal the port's fz=0 gz=0)"""
import ctypes, sys, time, zlib
import numpy as np
from mlcodec import _ggufq as C
L = ctypes.CDLL(sys.argv[1]); label = sys.argv[2]; exact = "nofuse" in label
GT = {"IQ2_XXS": 16, "IQ2_XS": 17, "IQ3_XXS": 18, "IQ1_S": 19, "IQ3_S": 21, "IQ2_S": 22, "IQ1_M": 29}
L.iq2xs_init_impl.argtypes = [ctypes.c_int]; L.iq3xs_init_impl.argtypes = [ctypes.c_int]
for t in ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ1_S", "IQ1_M"): L.iq2xs_init_impl(GT[t])
L.iq3xs_init_impl(256); L.iq3xs_init_impl(512)
for ty in ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M"):
    try: z = np.load("C:/tmp/iqdata/M_%s.npz" % ty)
    except Exception as e: print("REF %s: no fixture" % ty); continue
    IM = np.load("C:/tmp/iqdata/imatrix_coder05.npz"); name = str(z["names"][0]); cols = int(z["cols"][0]); n = min(4096, z["x0"].size // 256)
    x = np.ascontiguousarray(z["x0"].reshape(-1)[:n * 256].reshape(n, 256).astype(np.float32)); q = np.ascontiguousarray(IM[name].astype(np.float32)[np.arange(n * 256) % cols].reshape(n, 256))
    f = getattr(L, "quantize_" + ty.lower()); f.restype = ctypes.c_size_t; f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    bs = C.info(ty)[0]; out = np.zeros(n * bs + 64, np.uint8); f(x.ctypes.data, out.ctypes.data, 1, 8 * 256, q.ctypes.data); tr = 1e9
    for _ in range(3):
        t = time.perf_counter(); sz = f(x.ctypes.data, out.ctypes.data, 1, n * 256, q.ctypes.data); tr = min(tr, time.perf_counter() - t)
    assert sz == n * bs, (sz, n * bs); ref = out[:n * bs].reshape(n, bs)
    fz, gz = (0, 0) if exact else (C.FZ_GCC, C.GZ_ALL); C.requant(ty, x[:8], q[:8], 1, fz, gz); tp = 1e9
    for _ in range(3):
        t = time.perf_counter(); p = C.requant(ty, x, q, 1, fz, gz); tp = min(tp, time.perf_counter() - t)
    same = int((p == ref).all(1).sum())
    print("REF %-8s %s: ggml %.2f MB/s, port %.2f MB/s of the quant file, one thread: port %.2f x ggml | blocks equal %d of %d" % (ty, label, n * bs / 1e6 / tr, n * bs / 1e6 / tp, tr / tp, same, n), flush=True)
