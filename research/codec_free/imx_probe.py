"""PREDICTION_imatrix.md: recover per-column importance weights from the parity flips of an IQ2_XXS / IQ3_XXS tensor.
usage: imx_probe.py <fixture.npz> <columns>"""
import sys
import numpy as np
from gguf import quants as Q
z = np.load(sys.argv[1]); ty = str(z["ty"]); NC = int(sys.argv[2]); KS = ((np.frombuffer(Q.IQ2_XXS.ksigns, np.uint8)[:, None] >> np.arange(8)) & 1).astype(bool)
cls = getattr(Q, ty); cls.init_grid(); grid = np.asarray(cls.grid).reshape(cls.grid_shape).astype(np.float32); gw = grid.shape[1]
W = []
for k in range(len(z["names"])):
    blk = z["b%d" % k]; x = z["x%d" % k]; n = len(blk); d = blk[:, :2].copy().view(np.float16).astype(np.float32)
    if ty == "IQ2_XXS":
        qs = blk[:, 2:].copy().view(np.uint32).reshape(n, 8, 2); gi = qs[..., 0].copy().view(np.uint8).reshape(n, 32).astype(np.int32); aux = qs[..., 1]; db = np.repeat(d * (0.5 + (aux >> 28).astype(np.float32)) * 0.25, 4, axis=1)
    else:
        gi = blk[:, 2:66].astype(np.int32); aux = blk[:, 66:].copy().view(np.uint32).reshape(n, 8); db = np.repeat(d * (0.5 + (aux >> 28).astype(np.float32)) * 0.5, 8, axis=1)
    neg = KS[((aux[..., None] >> np.array([0, 7, 14, 21], np.uint32)) & 0x7F).reshape(n, 32)]                 # (n, 32, 8) stored signs
    rows = n * 256 // NC; assert rows * NC == n * 256, "columns do not divide the fixture"
    xs = x.reshape(n, 32, 8); sig2 = 2 * (x ** 2).sum(1, keepdims=True) / 256                                  # per block
    f = np.sqrt(sig2[:, :, None] + xs ** 2) * xs ** 2                                                          # the quantiser's criterion without qw
    col = (np.arange(n * 256) % NC).reshape(n, 32, 8); rown = (np.arange(n * 256) // NC).reshape(n, 32, 8)[:, :, 0]
    rneg = xs < 0; odd = rneg.sum(2) % 2 == 1; diff = rneg != neg; one = odd & (diff.sum(2) == 1); jstar = diff.argmax(2)
    tr = one & (rown < rows // 2); te = one & (rown >= rows // 2)
    lf = np.log(np.maximum(f, 1e-45)); th = np.zeros(NC, np.float64)                                           # theta = log qw per column
    base_tr = float((lf[tr].argmin(1) == jstar[tr]).mean()); base_te = float((lf[te].argmin(1) == jstar[te]).mean())
    A = lf[tr].astype(np.float64); C = col[tr]; J = jstar[tr]; m = len(J); T = 0.5
    for it in range(300):                                                                                      # soft-min choice model, plain gradient steps
        s = -(A + th[C]) / T; s -= s.max(1, keepdims=True); p = np.exp(s); p /= p.sum(1, keepdims=True)
        g = p.copy(); g[np.arange(m), J] -= 1.0                                                                # d loss / d score = p - onehot; score = -(lf + theta)/T
        grad = np.zeros(NC); np.add.at(grad, C.reshape(-1), -g.reshape(-1) / T); cnt = np.bincount(C.reshape(-1), minlength=NC) + 1
        th -= 2.0 * grad / cnt; th -= th.mean()
    fit_tr = float(((A + th[C]).argmin(1) == J).mean()); fit_te = float(((lf[te] + th[col[te]]).argmin(1) == jstar[te]).mean())
    # all groups of the held-out half: whole sign pattern right?
    half = rown >= rows // 2
    def patt(theta):
        pn = rneg.copy(); im = (lf + theta[col]).argmin(2); ii, jj = np.nonzero(odd); pn[ii, jj, im[ii, jj]] ^= True; return float((pn == neg).all(2)[half].mean())
    # the row choice with weights: nearest row under sum w (y - g)^2, w = qw * sqrt(sig2 + x^2)
    sel = np.nonzero(half.reshape(-1))[0][:20000]; g8 = np.repeat(sel, 1)
    xs8 = xs.reshape(-1, 8)[sel]; ng8 = neg.reshape(-1, 8)[sel]; c8 = col.reshape(-1, 8)[sel]; s8 = np.repeat(sig2, 32, axis=1).reshape(-1)[sel]
    if gw == 8: y = (np.where(ng8, -xs8, xs8) / np.repeat(db, 1, axis=1).reshape(-1)[sel][:, None]).astype(np.float32); gt = gi.reshape(-1)[sel]; wq = 1
    else:
        y = (np.where(ng8, -xs8, xs8).reshape(-1, 2, 4) / db.reshape(-1, 2)[sel][:, :, None]).reshape(-1, 4).astype(np.float32); gt = gi.reshape(-1, 2)[sel].reshape(-1); wq = 2
    def rowhit(theta):
        w = (np.exp(theta[c8]) * np.sqrt(s8[:, None] + xs8 ** 2)).astype(np.float32).reshape(-1, gw); hit = 0
        for a in range(0, len(y), 4096):
            D = (w[a:a + 4096, None, :] * (y[a:a + 4096, None, :] - grid[None, :, :]) ** 2).sum(2); hit += int((D.argmin(1) == gt[a:a + 4096]).sum())
        return hit / len(y)
    un = 0
    for a in range(0, len(y), 4096): un += int((((y[a:a + 4096, None, :] - grid[None, :, :]) ** 2).sum(2).argmin(1) == gt[a:a + 4096]).sum())
    W.append(th.copy())
    print("%s %-22s %d rows x %d columns | odd groups with one flip: %d train, %d test | flipped weight guessed: train %.1f -> %.1f %%, HELD OUT %.1f -> %.1f %% | sign patterns exact (held-out half) %.1f -> %.1f %% | row = nearest (held-out, 20000 groups): plain %.1f %%, weights without qw %.1f %%, with fitted qw %.1f %% | spread of fitted log qw: sd %.2f"
          % (ty, str(z["names"][k])[:22], rows, NC, int(tr.sum()), int(te.sum()), 100 * base_tr, 100 * fit_tr, 100 * base_te, 100 * fit_te, 100 * patt(np.zeros(NC)), 100 * patt(th), 100 * un / len(y), 100 * rowhit(np.zeros(NC)), 100 * rowhit(th), float(th.std())), flush=True)
def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b)); return float(np.corrcoef(ra, rb)[0, 1])
print("rank correlation of the fitted weights between tensors: " + ", ".join("%.2f" % spearman(W[i], W[j]) for i in range(len(W)) for j in range(i + 1, len(W))))
