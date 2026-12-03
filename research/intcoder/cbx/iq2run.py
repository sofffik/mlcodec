"""exact port of ggml's IQ2_XXS matrix quantiser: how many real blocks does it reproduce whole? (probe, outside the package)"""
import ctypes, os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from mlcodec import _ggufq as C
here = os.path.dirname(os.path.abspath(__file__)); L = ctypes.CDLL(os.path.join(here, "iq2probe.dll")); pool = ThreadPoolExecutor(8)
L.iq2xxs_requant.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p]; L.iq2xxs_init()
z = np.load("C:/tmp/iqdata/M_IQ2_XXS.npz"); IM = np.load("C:/tmp/iqdata/imatrix_coder05.npz"); X = []; Q = []; B = []
for k in range(len(z["names"])):
    name = str(z["names"][k]); cols = int(z["cols"][k]); rows = z["x%d" % k].size // cols; nb = rows * cols // 256
    X.append(z["x%d" % k].reshape(-1)[:nb * 256].reshape(nb, 256)); B.append(z["b%d" % k][:nb]); Q.append(IM[name].astype(np.float32)[np.arange(nb * 256) % cols].reshape(nb, 256))
x = np.ascontiguousarray(np.concatenate(X)); act = np.ascontiguousarray(np.concatenate(B)); q = np.ascontiguousarray(np.concatenate(Q)); n = len(x); h = n // 2
def run(fz, gz, a=0, b=n):
    out = np.empty((b - a, 66), np.uint8); xs = x[a:b]; qs = q[a:b]; m = b - a; parts = [(i, min(m, i + m // 8 + 1)) for i in range(0, m, m // 8 + 1)]
    list(pool.map(lambda ab: L.iq2xxs_requant(xs[ab[0]:ab[1]].ctypes.data, ab[1] - ab[0], qs[ab[0]:ab[1]].ctypes.data, fz, gz, out[ab[0]:ab[1]].ctypes.data), parts)); return out
def stats(out, a=0, b=n):
    t = act[a:b]; same = (out == t).all(1); d = (out[:, :2] == t[:, :2]).all(1); ou = out[:, 2:].copy().view(np.uint32).reshape(-1, 8, 2); tu = t[:, 2:].copy().view(np.uint32).reshape(-1, 8, 2)
    return 100.0 * same.mean(), 100.0 * d.mean(), 100.0 * ((ou[..., 1] >> 28) == (tu[..., 1] >> 28)).mean(), 100.0 * (ou[..., 0].copy().view(np.uint8) == tu[..., 0].copy().view(np.uint8)).mean(), 100.0 * ((ou[..., 1] & 0x0FFFFFFF) == (tu[..., 1] & 0x0FFFFFFF)).mean()
for label, fz, gz in (("levels as int (before)", C.FZ_GCC, (1 << 13) - 1), ("levels as uint8, as ggml", C.FZ_GCC, (1 << 13) - 1 | 1 << 20), ("uint8, no fusion at all", 0, 1 << 20)):
    print("IQ2X %-26s whole block exact %.3f %% | d %.3f %% | multipliers %.3f %% | codebook rows %.3f %% | sign words %.3f %%" % ((label,) + stats(run(fz, gz))), flush=True)
best = (1 << 13) - 1 | 1 << 20; bs = stats(run(C.FZ_GCC, best, 0, h), 0, h)[0]
for p_ in range(3):
    ch = False
    for b in range(13):
        m = best ^ (1 << b); v = stats(run(C.FZ_GCC, m, 0, h), 0, h)[0]
        if v > bs: best, bs, ch = m, v, True
    if not ch: break
print("IQ2X search over this routine's 13 sites (mask A for the shared ones): first half %.3f %%, second half %.3f %%, sites fused %s" % (bs, stats(run(C.FZ_GCC, best, h, n), h, n)[0], [b for b in range(13) if best >> b & 1]))
print("IQ2X detail of the best: whole block %.3f %% | d %.3f %% | multipliers %.3f %% | codebook rows %.3f %% | sign words %.3f %% (%d blocks)" % (stats(run(C.FZ_GCC, best)) + (n,)))
