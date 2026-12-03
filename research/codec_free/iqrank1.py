"""PREDICTION_iqprobe.md, third probe: IQ1_S / IQ1_M. Rank of the stored row among the nearest ones given the block's own
step and shift; how well the shift bit and the 3-bit multiplier follow from the reference. usage: iqrank1.py <fixture.npz> [blocks]"""
import sys
import numpy as np
from gguf import quants as Q
def H(v):
    c = np.unique(np.asarray(v, np.int64).reshape(-1), return_counts=True)[1].astype(np.float64); p = c / c.sum(); return float(-(p * np.log2(p)).sum())
z = np.load(sys.argv[1]); ty = str(z["ty"]); nb = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
cls = getattr(Q, ty); cls.init_grid(); grid = np.asarray(cls.grid).reshape(cls.grid_shape).astype(np.float32); NG = len(grid); lev = np.array([-1, 0, 1], np.float32)
for k in range(2):
    blk = z["b%d" % k][:nb]; x = z["x%d" % k][:nb]; n = len(blk)
    if ty == "IQ1_S":
        d = blk[:, :2].copy().view(np.float16).astype(np.float32); qh = blk[:, 34:50].copy().view(np.uint16)             # (n, 8)
        sc = ((qh >> 12) & 7).astype(np.int32); dl = np.repeat(d * (2 * sc + 1), 4, axis=1); neg = np.repeat((qh & 0x8000) != 0, 4, axis=1)   # per group (n, 32)
        gi = blk[:, 2:34].astype(np.int32) | ((((qh[:, :, None] >> np.array([0, 3, 6, 9], np.uint16)) & 7).reshape(n, 32).astype(np.int32)) << 8); scw = 32; nd = 8
    else:
        s16 = blk[:, 48:56].copy().view(np.uint16); dd = (s16 & 0xF000) >> np.array([12, 8, 4, 0], np.uint16); d = (dd[:, 0] | dd[:, 1] | dd[:, 2] | dd[:, 3]).astype(np.uint16).view(np.float16).astype(np.float32)[:, None]
        sc = ((s16[:, :, None] >> np.array([0, 3, 6, 9], np.uint16)) & 7).reshape(n, 16).astype(np.int32); dl = np.repeat(d * (2 * sc + 1), 2, axis=1)
        qh = ((blk[:, 32:48, None] >> np.array([0, 4], np.uint8)) & 15).reshape(n, 32); gi = blk[:, 0:32].astype(np.int32) | ((qh & 7).astype(np.int32) << 8); neg = (qh & 8) != 0; scw = 16; nd = 32
    delta = np.where(neg, -0.125, 0.125).astype(np.float32)
    deq = cls.dequantize_blocks(blk.copy()).reshape(n, 256); rel = float(np.abs(deq - x).mean() / np.abs(x).mean())
    xs = x.reshape(n, 32, 8); y = (xs / np.maximum(dl, 1e-30)[:, :, None] - delta[:, :, None]).reshape(-1, 8).astype(np.float32); g = gi.reshape(-1); m = len(y)
    D = np.empty((m, NG), np.float32)
    for a in range(0, m, 4096): D[a:a + 4096] = ((y[a:a + 4096, None, :] - grid[None, :, :]) ** 2).sum(2)
    da = D[np.arange(m), g]; rank = (D < da[:, None]).sum(1); L = np.abs(y[:, :, None] - lev).argmin(2); yl = lev[L]; out = {}
    key = (L * (3 ** np.arange(8))).sum(1); uk, inv = np.unique(key, return_inverse=True); first = np.zeros(len(uk), np.int64); first[inv] = np.arange(m)
    dlat = ((yl[first][:, None, :] - grid[None, :, :]) ** 2).sum(2); order = np.argsort(dlat, axis=1, kind="stable")
    for K in (16, 32, 64):
        cand = order[:, :K][inv]; dc = np.take_along_axis(D, cand, axis=1); has = (cand == g[:, None]).any(1); r = (dc < da[:, None]).sum(1); code = np.where(has, r, K)
        c2 = np.bincount(code, minlength=K + 1).astype(np.float64); p = c2[c2 > 0] / c2.sum(); out[K] = (float(-(p * np.log2(p)).sum()) + (1 - has.mean()) * np.log2(NG), float(has.mean()))
    c = np.bincount(np.minimum(rank, 64), minlength=65).astype(np.float64); p = c[c > 0] / c.sum(); ex = float(-(p * np.log2(p)).sum()) + c[64] / m * np.log2(NG)
    # the shift: the sign that leaves the smaller rounding error of the sub-block / group, lattice rounding without the codebook
    w = xs / np.maximum(dl, 1e-30)[:, :, None]; e = []
    for dv in (0.125, -0.125):
        t = w - dv; q = lev[np.abs(t[..., None] - lev).argmin(-1)]; e.append(((t - q) ** 2).sum(2))
    pneg = e[1] < e[0]
    if ty == "IQ1_S": pn = (e[1].reshape(n, 8, 4).sum(2) < e[0].reshape(n, 8, 4).sum(2)); an = (qh & 0x8000) != 0
    else: pn = pneg; an = neg
    M = np.abs(x).reshape(n, 256 // scw, scw).max(-1); dsub = (d * (2 * sc + 1)); cst = float(np.median(dsub / np.maximum(M, 1e-30))); ps = np.clip(np.rint((cst * M / np.maximum(d, 1e-30) - 1) / 2), 0, 7).astype(np.int32)
    idx_bits = 32 * out[32][0]; shift_bits = nd * (H(np.where(pn == an, 0, 1)) if True else 1); sc_bits = sc.shape[1] * H(sc - ps) + 8
    print("%s %-20s (reference %s, mean |dequant - ref| / mean |ref| = %.2f) | row: exact %.1f %%, in 4 nearest %.1f %%, in 16 %.1f %% | bits an index: exact rank %.2f; table K=16 %.2f (holds %.1f %%), 32 %.2f (%.1f %%), 64 %.2f (%.1f %%) | shift bit guessed %.1f %% | multiplier: exact %.0f %%, residual %.2f bits (raw %.2f), c = %.4f | estimate %.0f of %d bits a block = %.1f %%"
          % (ty, str(z["names"][k])[:20], str(z["ref"]), rel, 100 * (rank == 0).mean(), 100 * (rank < 4).mean(), 100 * (rank < 16).mean(), ex, out[16][0], 100 * out[16][1], out[32][0], 100 * out[32][1], out[64][0], 100 * out[64][1],
             100 * (pn == an).mean(), 100 * (ps == sc).mean(), H(sc - ps), H(sc), cst, idx_bits + shift_bits + sc_bits, blk.shape[1] * 8, 100 * (idx_bits + shift_bits + sc_bits) / (blk.shape[1] * 8)), flush=True)
