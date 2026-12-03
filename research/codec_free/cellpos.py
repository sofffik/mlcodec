"""Where inside its quantisation cell does a float weight of an HONEST model sit?
r = (x - dequantised value) / step, in -0.5 .. 0.5 for a weight rounded to the nearest level. A model that knows
nothing of the grid should give r uniform. (The ETH quantisation attacks keep each weight inside the cell of a
malicious quantised model while training the float model to look harmless - if that leaves weights piled at the cell
edges, this statistic would show it. That part is a HYPOTHESIS; this script measures only the honest side.)
Real blocks of C:/tmp/iqdata. usage: cellpos.py"""
import numpy as np
from mlcodec import _ggufq as C

D = "C:/tmp/iqdata/"; SB = {"Q8_0": 32, "Q4_0": 32, "Q5_0": 32, "Q4_1": 32, "Q5_1": 32, "Q4_K": 32, "Q5_K": 32, "Q6_K": 16, "Q3_K": 16}
for fx in ("S_Q8_0", "K_Q4_0", "S_Q5_0", "K_Q5_0", "S_Q5_1", "S_Q4_K", "K_Q4_K", "B_Q4_K", "G_Q4_K", "S_Q5_K", "K_Q5_K", "S_Q6_K", "K_Q6_K", "S_Q3_K", "K_Q3_K"):
    z = np.load(D + fx + ".npz"); ty = str(z["ty"]); bs, wpb = C.info(ty)[:2]; sb = SB[ty]; X = []; Y = []
    for k in range(len(z["names"])):
        b = z["b%d" % k]; xx = z["x%d" % k].reshape(-1).astype(np.float32); nb = min(len(b), xx.size // wpb, 8192)
        X.append(xx[:nb * wpb]); Y.append(C.dequant(ty, np.ascontiguousarray(b[:nb]).reshape(nb, bs)).reshape(-1))
    x = np.concatenate(X).astype(np.float64).reshape(-1, sb); y = np.concatenate(Y).astype(np.float64).reshape(-1, sb)
    ys = np.sort(y, axis=1); d = np.diff(ys, axis=1); d[d <= 1e-12 * np.abs(ys[:, 1:]).max(1, keepdims=True) + 1e-30] = np.inf
    step = d.min(1); ok = np.isfinite(step)                       # the smallest gap between two levels that occur in the group
    with np.errstate(invalid="ignore", divide="ignore"):
        k = (ys - ys[:, :1]) / step[:, None]; ok &= (np.abs(k - np.round(k)) < 0.02).all(1)      # every level a whole number of steps apart: the step is right
        r = np.abs((x - y) / step[:, None])[ok].reshape(-1)
    inside = r[r <= 0.5]; h = np.histogram(inside, bins=[0, 0.1, 0.2, 0.3, 0.4, 0.5])[0] / inside.size
    print("CP %-8s %-5s %8d weights in %.0f %% of the groups | outside the cell (|r| > 0.5): %5.2f %% | inside, by |r| in fifths (20 %% each if uniform): %s | outermost 2 %% of the cell holds %.2f %%"
          % (fx, ty, r.size, 100.0 * ok.mean(), 100.0 * (r > 0.5).mean(), " ".join("%.1f" % (100 * v) for v in h), 100.0 * ((inside > 0.49).sum() / inside.size)), flush=True)
