import ctypes, numpy as np
from mlcodec import _ggufq as C
L = C.lib(); L.gq_cnt.argtypes = [ctypes.c_void_p]; o = np.zeros(3, np.int64)
for ty in ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S"):
    z = np.load("C:/tmp/iqdata/M_%s.npz" % ty); IM = np.load("C:/tmp/iqdata/imatrix_coder05.npz"); name = str(z["names"][0]); cols = int(z["cols"][0]); n = 2048
    x = np.ascontiguousarray(z["x0"].reshape(-1)[:n * 256].reshape(n, 256)); q = np.ascontiguousarray(IM[name].astype(np.float32)[np.arange(n * 256) % cols].reshape(n, 256))
    C.requant(ty, x[:4], q[:4], 1, C.FZ_GCC, C.GZ_ALL); L.gq_cnt(o.ctypes.data); C.requant(ty, x, q, 1, C.FZ_GCC, C.GZ_ALL); L.gq_cnt(o.ctypes.data)
    print("CNT %-8s a block: %d group roundings in the scale loop, %d of them off the grid (%.0f %%), %.0f neighbours a search, %.0f neighbour distances a block" % (ty, o[2] / n, o[0] / n, 100.0 * o[0] / o[2], o[1] / max(1, o[0]), o[1] / n))
