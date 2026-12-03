import ctypes, os, sys
import numpy as np
from mlcodec import _ggufq as C
here = os.path.dirname(os.path.abspath(__file__)); L = ctypes.CDLL(os.path.join(here, "iq2probe2.dll"))
L.iq2xxs_trace.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
L.iq2xxs_requant.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p]
z = np.load("C:/tmp/iqdata/M_IQ2_XXS.npz"); IM = np.load("C:/tmp/iqdata/imatrix_coder05.npz"); X = []; Q = []; B = []
for k in range(len(z["names"])):
    name = str(z["names"][k]); cols = int(z["cols"][k]); rows = z["x%d" % k].size // cols; nb = rows * cols // 256
    X.append(z["x%d" % k].reshape(-1)[:nb * 256].reshape(nb, 256)); B.append(z["b%d" % k][:nb]); Q.append(IM[name].astype(np.float32)[np.arange(nb * 256) % cols].reshape(nb, 256))
x = np.ascontiguousarray(np.concatenate(X)); act = np.ascontiguousarray(np.concatenate(B)); q = np.ascontiguousarray(np.concatenate(Q)); bad = np.load(os.path.join(here, "iq2_bad.npy"))
for bi in bad[[0, 7, 20, 41]]:
    o = np.empty((1, 66), np.uint8); xs = np.ascontiguousarray(x[bi:bi + 1]); qs = np.ascontiguousarray(q[bi:bi + 1]); L.iq2xxs_requant(xs.ctypes.data, 1, qs.ctypes.data, C.FZ_GCC, 8191, o.ctypes.data)
    ou = o[0, 2:].copy().view(np.uint32).reshape(8, 2); tu = act[bi, 2:].copy().view(np.uint32).reshape(8, 2); ib = int(np.flatnonzero(ou[:, 0] != tu[:, 0])[0])
    print("TR block %d sub-block %d: stored rows %s mult %d | ours rows %s mult %d | d stored %d ours %d" % (bi, ib, list(tu[ib:ib + 1, 0].copy().view(np.uint8)), tu[ib, 1] >> 28, list(ou[ib:ib + 1, 0].copy().view(np.uint8)), ou[ib, 1] >> 28, act[bi, :2].copy().view(np.uint16)[0], o[0, :2].copy().view(np.uint16)[0]), flush=True)
    sys.stdout.flush(); L.iq2xxs_trace(xs.ctypes.data, 1, qs.ctypes.data, C.FZ_GCC, 8191, o.ctypes.data, ib); ctypes.CDLL("msvcrt").fflush(None)
