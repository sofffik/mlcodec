"""exact port of ggml's codebook quantisers (generic routine): share of real blocks reproduced whole, per type; and speed"""
import ctypes, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from mlcodec import _ggufq as C
here = os.path.dirname(os.path.abspath(__file__)); L = ctypes.CDLL(os.path.join(here, "cbxprobe.dll")); pool = ThreadPoolExecutor(8)
L.gq_cbx_requant.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p]; L.gq_cbx_prepare.argtypes = [ctypes.c_int]
TID = {"IQ2_XXS": 16, "IQ2_XS": 17, "IQ3_XXS": 18, "IQ2_S": 22, "IQ3_S": 21}; BS = {"IQ2_XXS": 66, "IQ2_XS": 74, "IQ2_S": 82, "IQ3_XXS": 98, "IQ3_S": 110}
def load(path, imx):
    z = np.load(path); IM = np.load(imx) if imx else None; X = []; Q = []; B = []
    for k in range(len(z["names"])):
        name = str(z["names"][k]); cols = int(z["cols"][k]); rows = z["x%d" % k].size // cols; nb = rows * cols // 256
        X.append(z["x%d" % k].reshape(-1)[:nb * 256].reshape(nb, 256)); B.append(z["b%d" % k][:nb])
        if IM is not None: Q.append(IM[name].astype(np.float32)[np.arange(nb * 256) % cols].reshape(nb, 256))
    return np.ascontiguousarray(np.concatenate(X)), np.ascontiguousarray(np.concatenate(B)), (np.ascontiguousarray(np.concatenate(Q)) if Q else None)
def run(ty, x, q, fz, gz):
    n = len(x); out = np.empty((n, BS[ty]), np.uint8); parts = [(i, min(n, i + n // 8 + 1)) for i in range(0, n, n // 8 + 1)]
    def one(ab):
        a, b = ab; r = L.gq_cbx_requant(TID[ty], x[a:b].ctypes.data, b - a, q[a:b].ctypes.data if q is not None else None, fz, gz, out[a:b].ctypes.data); assert r == 0
    list(pool.map(one, parts)); return out
G = (1 << 13) - 1
for ty, path, imx in [a.split(",") for a in sys.argv[1:]]:
    t = time.time(); assert L.gq_cbx_prepare(TID[ty]) == 0; tp = time.time() - t
    x, act, q = load(path, imx or None); n = len(x); t = time.time(); o = run(ty, x, q, C.FZ_GCC, G); dt = time.time() - t
    ex = 100.0 * (o == act).all(1).mean(); bytes_ex = 100.0 * (o == act).mean(); o0 = run(ty, x, q, 0, 0)
    print("CBX %-8s %-22s %6d blocks: whole block exact %.3f %% (bytes equal %.3f %%) | no fusion %.3f %% | tables %.1f s, %.1f MB/s of the quant file on 8 threads" % (ty, os.path.basename(path), n, ex, bytes_ex, 100.0 * (o0 == act).all(1).mean(), tp, n * BS[ty] / 1e6 / dt), flush=True)
    if ex < 99.99:
        best, bs, h = G, 100.0 * (o[:n // 2] == act[:n // 2]).all(1).mean(), n // 2
        for b in range(13):
            v = 100.0 * (run(ty, x[:h], q[:h] if q is not None else None, C.FZ_GCC, best ^ (1 << b)) == act[:h]).all(1).mean()
            if v > bs: best, bs = best ^ (1 << b), v
        print("CBX          one pass of site flips: %.3f %% with own sites off %s" % (bs, [b for b in range(13) if not best >> b & 1]))
        d = (o[:, :2] == act[:, :2]).all(1).mean(); print("CBX          d exact %.3f %%; first differing byte positions: %s" % (100 * d, np.bincount(np.argmax(o != act, 1)[~(o == act).all(1)], minlength=BS[ty]).nonzero()[0][:20]))
