"""PREDICTION_iqprobe.md, second probe: rank of the true codebook entry among the nearest ones, and the fast table.
usage: iqrank.py <fixture.npz> [blocks]"""
import sys
import numpy as np
from gguf import quants as Q

def H(c):
    p = c[c > 0] / c.sum(); return float(-(p * np.log2(p)).sum())

def main():
    z = np.load(sys.argv[1]); ty = str(z["ty"]); nb = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
    cls = getattr(Q, ty); cls.init_grid(); grid = np.asarray(cls.grid).reshape(cls.grid_shape).astype(np.float32); NG, gw = grid.shape
    lev = np.array(sorted(set(grid.reshape(-1).tolist())), np.float32); KS = ((np.frombuffer(Q.IQ2_XXS.ksigns, np.uint8)[:, None] >> np.arange(8)) & 1).astype(bool)
    tot = {}
    for k in range(len(z["names"])):
        blk = z["b%d" % k][:nb]; x = z["x%d" % k][:nb]; n = blk.shape[0]; d = blk[:, :2].copy().view(np.float16).astype(np.float32)
        if ty == "IQ2_XXS":
            qs = blk[:, 2:].copy().view(np.uint32).reshape(n, 8, 2); gi = qs[..., 0].copy().view(np.uint8).reshape(n, 32).astype(np.int32); aux = qs[..., 1]
            db = np.repeat(d * (0.5 + (aux >> 28).astype(np.float32)) * 0.25, 4, axis=1); neg = KS[((aux[..., None] >> np.array([0, 7, 14, 21], np.uint32)) & 0x7F).reshape(n, 32)]; par = True
        elif ty == "IQ3_XXS":
            gi = blk[:, 2:66].astype(np.int32); aux = blk[:, 66:].copy().view(np.uint32).reshape(n, 8)
            db = np.repeat(d * (0.5 + (aux >> 28).astype(np.float32)) * 0.5, 8, axis=1); neg = KS[((aux[..., None] >> np.array([0, 7, 14, 21], np.uint32)) & 0x7F).reshape(n, 32)]; par = True
        elif ty == "IQ2_S":
            qh = ((blk[:, 66:74, None] >> np.array([0, 2, 4, 6], np.uint8)) & 3).reshape(n, 32).astype(np.int32); gi = blk[:, 2:34].astype(np.int32) | (qh << 8)
            sc = np.stack([blk[:, 74:82] & 15, blk[:, 74:82] >> 4], axis=2).reshape(n, 16).astype(np.float32); db = np.repeat(d * (0.5 + sc) * 0.25, 2, axis=1)
            neg = ((blk[:, 34:66, None] >> np.arange(8, dtype=np.uint8)) & 1).astype(bool); par = False
        elif ty == "IQ3_S":
            hb = ((blk[:, 66:74, None] >> np.arange(8, dtype=np.uint8)) & 1).reshape(n, 64).astype(np.int32); gi = blk[:, 2:66].astype(np.int32) | (hb << 8)
            sc = np.stack([blk[:, 106:110] & 15, blk[:, 106:110] >> 4], axis=2).reshape(n, 8).astype(np.float32); db = np.repeat(d * (1 + 2 * sc), 8, axis=1)
            neg = ((blk[:, 74:106, None] >> np.arange(8, dtype=np.uint8)) & 1).astype(bool); par = False
        xs = x.reshape(n, 32, 8); pn = xs < 0
        if par:
            odd = pn.sum(2) % 2 == 1; im = np.abs(xs).argmin(2); ii, jj = np.nonzero(odd); pn[ii, jj, im[ii, jj]] ^= True
        sp = float((pn == neg).all(2).mean()); sb = float((pn == neg).mean())
        y = (np.where(neg, -xs, xs).reshape(n, -1, gw) / np.maximum(db, 1e-30)[:, :, None]).reshape(-1, gw).astype(np.float32); g = gi.reshape(-1); m = len(y)
        # exact ranking against the whole codebook
        D = ((y[:, None, :] - grid[None, :, :]) ** 2).sum(2) if m * NG * gw < 3e8 else None
        if D is None:
            D = np.empty((m, NG), np.float32)
            for a in range(0, m, 8192): D[a:a + 8192] = ((y[a:a + 8192, None, :] - grid[None, :, :]) ** 2).sum(2)
        da = D[np.arange(m), g]; rank = (D < da[:, None]).sum(1)
        # the fast table: the rounded lattice point's K nearest entries
        L = np.abs(y[:, :, None] - lev[None, None, :]).argmin(2); yl = lev[L]; out = {}
        for K in (4, 8, 16, 32):
            c = np.bincount(np.minimum(rank, K), minlength=K + 1).astype(np.float64); esc = c[K] / m
            out["exact%d" % K] = H(c) + esc * np.log2(NG)
            # candidates: K nearest entries to the lattice point (distance in grid values), found per distinct lattice point
            key = (L * (len(lev) ** np.arange(gw))).sum(1); uk, inv = np.unique(key, return_inverse=True); first = np.zeros(len(uk), np.int64); first[inv] = np.arange(m)
            dl = ((yl[first][:, None, :] - grid[None, :, :]) ** 2).sum(2); cand = np.argsort(dl, axis=1, kind="stable")[:, :K][inv]      # (m, K)
            dc = np.take_along_axis(D, cand, axis=1); isin = cand == g[:, None]; has = isin.any(1)
            r = (dc < da[:, None]).sum(1); code = np.where(has, r, K); c2 = np.bincount(code, minlength=K + 1).astype(np.float64)
            out["lut%d" % K] = H(c2) + (1 - has.mean()) * np.log2(NG); out["has%d" % K] = float(has.mean())
        ongrid = (D.min(1) >= 0); hit0 = float((rank == 0).mean())
        raw = H(np.array([hit0, 1 - hit0]) * m) + (1 - hit0) * np.log2(NG)
        print("%s %-22s signs: patterns %.1f %%, bits %.2f %% | index: exact %.1f %%, in 4 nearest %.1f %%, in 16 %.1f %% | bits an index: field on a miss %.2f; exact rank K=4 %.2f, 8 %.2f, 16 %.2f, 32 %.2f; table K=4 %.2f (holds %.1f %%), 8 %.2f (%.1f %%), 16 %.2f (%.1f %%), 32 %.2f (%.1f %%)"
              % (ty, str(z["names"][k])[:22], 100 * sp, 100 * sb, 100 * hit0, 100 * (rank < 4).mean(), 100 * (rank < 16).mean(), raw, out["exact4"], out["exact8"], out["exact16"], out["exact32"],
                 out["lut4"], 100 * out["has4"], out["lut8"], 100 * out["has8"], out["lut16"], 100 * out["has16"], out["lut32"], 100 * out["has32"]), flush=True)

main()
