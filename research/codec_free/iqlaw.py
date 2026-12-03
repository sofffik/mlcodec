"""Before building: how well can the law of a codebook block (fp16 scale d, a 4-bit multiplier a sub-block) be predicted
from the float weights? Estimators of the multiplier GIVEN the stored d; then of d itself. Real fixtures.
usage: iqlaw.py <fixture.npz> [blocks]"""
import sys
import numpy as np
from gguf import quants as Q

def H(v):
    c = np.unique(np.asarray(v, np.int64).reshape(-1), return_counts=True)[1].astype(np.float64); p = c / c.sum(); return float(-(p * np.log2(p)).sum())

z = np.load(sys.argv[1]); ty = str(z["ty"]); nb = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
cls = getattr(Q, ty); cls.init_grid(); grid = np.asarray(cls.grid).reshape(cls.grid_shape).astype(np.float32); lev = np.array(sorted(set(grid.reshape(-1).tolist())), np.float32)
for k in range(2):
    blk = z["b%d" % k][:nb]; x = z["x%d" % k][:nb]; n = len(blk); d = blk[:, :2].copy().view(np.float16).astype(np.float32)[:, 0]
    if ty == "IQ2_XXS": l = (blk[:, [9 + 8 * i for i in range(8)]] >> 4).astype(np.int32); f = 0.25; a0 = 0.5; m = 1.0; sw = 32
    elif ty == "IQ3_XXS": l = (blk[:, [69 + 4 * i for i in range(8)]] >> 4).astype(np.int32); f = 0.5; a0 = 0.5; m = 1.0; sw = 32
    elif ty == "IQ2_S": sc = blk[:, 74:82]; l = np.stack([sc & 15, sc >> 4], axis=2).reshape(n, 16).astype(np.int32); f = 0.25; a0 = 0.5; m = 1.0; sw = 16
    elif ty == "IQ3_S": sc = blk[:, 106:110]; l = np.stack([sc & 15, sc >> 4], axis=2).reshape(n, 8).astype(np.int32); f = 1.0; a0 = 1.0; m = 2.0; sw = 32
    ns = 256 // sw; xs = np.abs(x).reshape(n, ns, sw)                        # db(l) = d * (a0 + m * l) * f
    dbl = d[:, None, None] * (a0 + m * np.arange(16, dtype=np.float32))[None, None, :] * f      # (n, 1, 16)
    out = {}
    # E3: the multiplier whose lattice rounding of the sub-block has the least squared error
    err = np.empty((n, ns, 16), np.float32)
    for j in range(16):
        y = xs / dbl[:, :, j:j + 1]; q = lev[np.abs(y[..., None] - lev).argmin(-1)]; err[:, :, j] = ((y - q) ** 2).sum(-1) * dbl[:, :, j] ** 2
    out["lattice search"] = err.argmin(-1)
    # E1 / E2: a constant times rms or mean |x|, the constant fitted on the tensor (median)
    for nm, st in (("rms", np.sqrt((xs ** 2).mean(-1))), ("mean |x|", xs.mean(-1)), ("max |x|", xs.max(-1))):
        dba = d[:, None] * (a0 + m * l) * f; c = np.median(dba / np.maximum(st, 1e-30)); out["c * " + nm] = np.clip(np.rint((c * st / (d[:, None] * f) - a0) / m), 0, 15).astype(np.int32)
    s = "%s %-20s multipliers: raw entropy %.2f bits" % (ty, str(z["names"][k])[:20], H(l.reshape(-1)))
    for nm, p in out.items(): s += " | %s: exact %.0f %%, within 1 %.0f %%, residual entropy %.2f" % (nm, 100 * (p == l).mean(), 100 * (np.abs(p - l) <= 1).mean(), H((l - p).reshape(-1)))
    # d: the largest multiplier of a block is 15 in ggml's quantiser? then d = max sub-block scale / (a0 + 15 m) / f
    best = out["lattice search"]
    s += " | blocks whose largest multiplier is 15: %.0f %%" % (100 * (l.max(1) == 15).mean())
    # d predicted from the reference alone: scale of the sub-block of largest rms, constant fitted
    rms = np.sqrt((xs ** 2).mean(-1)); c = np.median(d / rms.max(1)); dp = (c * rms.max(1)).astype(np.float16); dd = d.astype(np.float16).view(np.int16).astype(np.int32) - dp.view(np.int16).astype(np.int32)
    s += " | d from the largest rms: fp16 difference entropy %.2f bits (raw 16; |diff| median %d)" % (H(dd), int(np.median(np.abs(dd))))
    print(s, flush=True)
