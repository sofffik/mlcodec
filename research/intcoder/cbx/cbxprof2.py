import ctypes, time, numpy as np
from mlcodec import _ggufq as C
L = C.lib(); L.gq_tt.argtypes = [ctypes.c_void_p]; o = np.zeros(10, np.uint64)
for ty in ("IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ3_S"):
    z = np.load("C:/tmp/iqdata/M_%s.npz" % ty); IM = np.load("C:/tmp/iqdata/imatrix_coder05.npz"); name = str(z["names"][0]); cols = int(z["cols"][0]); n = 2048
    x = np.ascontiguousarray(z["x0"].reshape(-1)[:n * 256].reshape(n, 256)); q = np.ascontiguousarray(IM[name].astype(np.float32)[np.arange(n * 256) % cols].reshape(n, 256))
    C.requant(ty, x[:4], q[:4], 1, C.FZ_GCC, C.GZ_ALL); L.gq_tt(o.ctypes.data); t0 = time.perf_counter(); C.requant(ty, x, q, 1, C.FZ_GCC, C.GZ_ALL); dt = time.perf_counter() - t0; L.gq_tt(o.ctypes.data); t = o.astype(float); calls = t[5]
    print("PF2 %-8s a block: %.0f searches, new lattice point %.0f %% of them, %.1f neighbours a list, %.2f left inside the bound (more than one in %.1f %% of searches) | cycles a search: bound %.0f, coefficients %.0f, scores %.0f, float sums of those left %.0f | all searches %.0f k cycles a block; whole block %.0f k cycles"
          % (ty, calls / n, 100 * t[6] / calls, t[8] / calls, t[7] / calls, 100 * t[9] / calls, t[0] / calls, t[1] / calls, t[2] / calls, t[3] / calls, t[:4].sum() / n / 1e3, dt * 2.6e9 / n / 1e3))
