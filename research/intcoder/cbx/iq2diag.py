"""what is in the 0.2 % of IQ2_XXS blocks the exact port misses: joint mask search (shared + own sites) and the shape of the misses"""
import ctypes, os, sys, time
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
ex = lambda o, a, b: 100.0 * (o == act[a:b]).all(1).mean()
t = time.time(); G = (1 << 13) - 1; fz = C.FZ_GCC; gz = G; bs = ex(run(fz, gz, 0, h), 0, h); print("IQ2D one pass over half the blocks %.1f s; start %.3f %%" % (time.time() - t, bs), flush=True)
sites = [("f", b) for b in (0, 1) + tuple(range(19, 33))] + [("g", b) for b in range(13)]
for p_ in range(3):
    ch = False
    for kind, b in sites:
        f2, g2 = (fz ^ (1 << b), gz) if kind == "f" else (fz, gz ^ (1 << b)); v = ex(run(f2, g2, 0, h), 0, h)
        if v > bs: fz, gz, bs, ch = f2, g2, v, True; print("IQ2D   flip %s%d -> %.3f %%" % (kind, b, v), flush=True)
    if not ch: break
o = run(fz, gz); print("IQ2D joint search: first half %.3f %%, second half %.3f %%; fz %#x (mask A %#x), own sites off %s" % (bs, ex(o[h:], h, n), fz, C.FZ_GCC, [b for b in range(13) if not gz >> b & 1]))
ou = o[:, 2:].copy().view(np.uint32).reshape(-1, 8, 2); tu = act[:, 2:].copy().view(np.uint32).reshape(-1, 8, 2)
rows_o = ou[..., 0].copy().view(np.uint8).reshape(-1, 8, 4); rows_t = tu[..., 0].copy().view(np.uint8).reshape(-1, 8, 4); bad = (rows_o != rows_t).sum(2)      # per sub-block: rows that differ
mo = ou[..., 1] >> 28; mt = tu[..., 1] >> 28; sg = (ou[..., 1] & 0x0FFFFFFF) != (tu[..., 1] & 0x0FFFFFFF); dd = (o[:, :2] != act[:, :2]).any(1)
blk = ~(o == act).all(1); print("IQ2D blocks missed %d of %d; of them: d differs %d, only multipliers differ (no row) %d, a row differs %d" % (blk.sum(), n, (blk & dd).sum(), (blk & ((mo != mt).any(1)) & ~(bad > 0).any(1)).sum(), (blk & (bad > 0).any(1)).sum()))
print("IQ2D sub-blocks with rows differing: 1 row %d, 2 rows %d, 3 rows %d, 4 rows %d; sub-blocks with sign word differing %d" % tuple([(bad == k).sum() for k in (1, 2, 3, 4)] + [sg.sum()]))
# is the stored block as good as ours by ggml's own measure? compare multipliers when d equal
same_d = ~dd & blk; dm = (mo.astype(int) - mt.astype(int))[same_d]; print("IQ2D where d equal: multiplier differences histogram", dict(zip(*np.unique(dm[dm != 0], return_counts=True))))
dv = o[:, :2].copy().view(np.uint16).astype(int)[:, 0] - act[:, :2].copy().view(np.uint16).astype(int)[:, 0]; print("IQ2D d differences (fp16 code steps)", dict(zip(*np.unique(dv[dv != 0], return_counts=True))))
np.save(os.path.join(here, "iq2_bad.npy"), np.flatnonzero(blk))
