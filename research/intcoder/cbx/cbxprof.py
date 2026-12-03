import ctypes, numpy as np
from mlcodec import _ggufq as C
L = C.lib(); L.gq_tt.argtypes = [ctypes.c_void_p]; o = np.zeros(8, np.uint64)
for ty in ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S"):
    z = np.load("C:/tmp/iqdata/M_%s.npz" % ty); IM = np.load("C:/tmp/iqdata/imatrix_coder05.npz"); name = str(z["names"][0]); cols = int(z["cols"][0]); n = 2048
    x = np.ascontiguousarray(z["x0"].reshape(-1)[:n * 256].reshape(n, 256)); q = np.ascontiguousarray(IM[name].astype(np.float32)[np.arange(n * 256) % cols].reshape(n, 256))
    C.requant(ty, x[:4], q[:4], 1, C.FZ_GCC, C.GZ_ALL); L.gq_tt(o.ctypes.data); C.requant(ty, x, q, 1, C.FZ_GCC, C.GZ_ALL); L.gq_tt(o.ctypes.data); t = o.astype(float); tot = t.sum()
    print("PROF %-8s share of time: weights+signs %.0f %% | starting scale %.0f %% | rounding %.0f %% | grid lookup + neighbour search %.0f %% | sums + compare %.0f %% | last pass + packing %.0f %% | %.0f k cycles a block" % ((ty,) + tuple(100 * t[i] / tot for i in (0, 1, 2, 3, 4, 5)) + (tot / n / 1e3,)))
