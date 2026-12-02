"""Before building anything: how well can the codebook types be predicted from the float weights?
Types IQ2_XXS (4.7 % of the Hub's GGUF bytes), IQ3_XXS (3.1 %), IQ2_S (2.6 %) - the coder does not predict them today.
A real repository with a BF16 file and files of these types; tensors fetched by range requests. For each group of
weights, GIVEN the block's own scales (stored): the sign pattern predicted from the signs of the float weights (with
the quantiser's parity flip), the codebook entry predicted as the nearest one. Counted: exact sign patterns, exact
codebook indices; from them an estimate of the cost in bits a weight (entropy of hit / miss + the raw field on a miss).
usage: iqprobe.py <repo> <float file> <quant file> <type>"""
import mmap, os, sys
import numpy as np
os.environ.setdefault("WORK", os.path.join(os.environ.get("TEMP", "/tmp"), "iq_work"))
import xscore_job as X
from mlcodec import gguf_repo as G
from gguf import quants as Q


def h2(p):
    p = min(max(p, 1e-12), 1 - 1e-12); return float(-(p * np.log2(p) + (1 - p) * np.log2(1 - p)))


def ksigns():
    k = np.frombuffer(Q.IQ2_XXS.ksigns, np.uint8); return ((k[:, None] >> np.arange(8)) & 1).astype(bool)      # (128, 8): True = negative


def nearest(grid, y, chunk=1 << 15):
    """index of the grid row nearest to each row of y (squared distance)"""
    g = grid.astype(np.float32); g2 = (g * g).sum(1); out = np.empty(len(y), np.int32)
    for a in range(0, len(y), chunk):
        z = y[a:a + chunk]; out[a:a + chunk] = np.argmin(g2[None, :] - 2.0 * (z @ g.T), axis=1)
    return out


def probe(ty, blk, x):
    n = blk.shape[0]; cls = getattr(Q, ty); cls.init_grid(); grid = np.asarray(cls.grid).reshape(cls.grid_shape).astype(np.float32); KS = ksigns()
    d = blk[:, :2].copy().view(np.float16).astype(np.float32)
    if ty == "IQ2_XXS":
        qs = blk[:, 2:].copy().view(np.uint32).reshape(n, 8, 2); gi = qs[..., 0].copy().view(np.uint8).reshape(n, 32); aux = qs[..., 1]
        db = (d * (0.5 + (aux >> 28).astype(np.float32)) * 0.25)[:, :, None]                      # (n, 8, 1): one scale per 32 weights
        si = ((aux[..., None] >> np.array([0, 7, 14, 21], np.uint32)) & 0x7F).reshape(n, 32); gw = 8; raw_bpw = 66 * 8 / 256; law_bits = 16 + 8 * 4; sign_field = 7; idx_field = 8
        db = np.repeat(db, 4, axis=1)                                                              # per group of 8
    elif ty == "IQ3_XXS":
        gi = blk[:, 2:66].reshape(n, 64); aux = blk[:, 66:].copy().view(np.uint32).reshape(n, 8)
        dbv = (d * (0.5 + (aux >> 28).astype(np.float32)) * 0.5)[:, :, None]
        si = ((aux[..., None] >> np.array([0, 7, 14, 21], np.uint32)) & 0x7F).reshape(n, 32); gw = 4; raw_bpw = 98 * 8 / 256; law_bits = 16 + 8 * 4; sign_field = 7; idx_field = 8
        db = np.repeat(dbv, 8, axis=1)                                                             # per group of 4 (8 groups per 32 weights)
    else:
        raise SystemExit("type not in this probe")
    xs = x.reshape(n, 32, 8)                                                                        # sign patterns are per 8 weights in both types
    act_neg = KS[si]                                                                                # (n, 32, 8)
    neg = xs < 0; odd = neg.sum(2) % 2 == 1; imin = np.abs(xs).argmin(2)                            # the quantiser flips one sign to keep the parity even
    pred_neg = neg.copy(); ii, jj = np.nonzero(odd); pred_neg[ii, jj, imin[ii, jj]] ^= True
    sign_hit = (pred_neg == act_neg).all(2); p_sign = float(sign_hit.mean())
    mag = np.where(act_neg, -xs, xs)                                                                # the values the grid has to match, with the file's own signs
    y = (mag.reshape(n, -1, gw) / np.maximum(db, 1e-30)).reshape(-1, gw).astype(np.float32)
    pg = nearest(grid, y).reshape(gi.shape); idx_hit = pg == gi; p_idx = float(idx_hit.mean())
    ng = gi.size; nsg = si.size
    bits = nsg * (h2(p_sign) + (1 - p_sign) * sign_field) + ng * (h2(p_idx) + (1 - p_idx) * idx_field) + n * law_bits
    deq = cls.dequantize_blocks(blk.copy()).reshape(n, 256); rel = float(np.abs(deq - x).mean() / np.abs(x).mean())
    return p_sign, p_idx, bits / (n * 256), raw_bpw, rel


def main():
    repo, ff, qf, ty = sys.argv[1:5]; files = dict(X.ggufs(repo)[0]); F = X.Remote(repo, ff, files[ff]); Qf = X.Remote(repo, qf, files[qf]); ft = {(t[0], t[2]): t for t in F.tl}
    done = 0; tot = [0.0, 0.0, 0.0, 0]
    import collections
    print("%s: tensor bytes by type %s" % (qf, ", ".join("%s %.0f %%" % (k, 100 * v / sum(t[4] for t in Qf.tl)) for k, v in collections.Counter({k: sum(t[4] for t in Qf.tl if t[1] == k) for k in {t[1] for t in Qf.tl}}).most_common(6))))
    for t in sorted(Qf.tl, key=lambda t: -t[4]):
        name, tty, n, off, nb = t[:5]
        if tty != ty or (name, n) not in ft: continue
        r = ft[(name, n)]; bs = G.BLOCK[ty][0] if ty in G.BLOCK else getattr(Q, ty).block_size and {"IQ2_XXS": 66, "IQ3_XXS": 98}[ty]; nblk = min(nb // bs, 8192); isz = 4 if r[1] == "F32" else 2
        Qf.need(off, off + nblk * bs); F.need(r[3], r[3] + nblk * 256 * isz)
        with open(Qf.path, "rb") as f1, open(F.path, "rb") as f2:
            qm = mmap.mmap(f1.fileno(), 0, access=mmap.ACCESS_READ); fm = mmap.mmap(f2.fileno(), 0, access=mmap.ACCESS_READ)
            blk = np.frombuffer(qm, np.uint8, nblk * bs, off).reshape(nblk, bs).copy(); x = G._ref_values(fm, r, 0, nblk * 256).reshape(nblk, 256).copy(); qm.close(); fm.close()
        ps, pi, bpw, raw, rel = probe(ty, blk, x)
        print("   %-30s %s %5d blocks | sign patterns exact %5.1f %% | codebook indices exact %5.1f %% | estimated %.2f bits a weight of %.2f raw = %.1f %% | mean |dequant - float| / mean |float| = %.2f"
              % (name[:30], ty, nblk, 100 * ps, 100 * pi, bpw, raw, 100 * bpw / raw, rel), flush=True)
        tot[0] += ps; tot[1] += pi; tot[2] += bpw / raw; tot[3] += 1; done += 1
        if done >= 4: break
    if tot[3]: print("IQPROBE %s %s: sign patterns exact %.1f %%, codebook indices exact %.1f %%, estimated cost %.1f %% of the type's size (stored as it is: about 100 %%)" % (qf, ty, 100 * tot[0] / tot[3], 100 * tot[1] / tot[3], 100 * tot[2] / tot[3]))
    else: print("IQPROBE %s: no tensor of type %s with a float partner" % (qf, ty))
    F.close(); Qf.close()


if __name__ == "__main__":
    main()
