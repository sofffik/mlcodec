"""Why 'tokens, no context' lost 0.5-1.2 bit to pcodec on the ERA5 median residuals: is it the token rule, or does pcodec
predict again? Then: a bank of exact linear predictors, each with and without contexts."""
import glob, os, sys
import numpy as np
from pcodec import standalone, ChunkConfig, DeltaSpec
sys.path.insert(0, "C:/tmp/ckpt-pub/intcoder"); sys.path.insert(0, "C:/tmp/mlcodec-pkg")
from cost_model import zig, tokens, ent_bits, cost, med_resid
import numcodecs, mlcodec.rules as rules


def H(x):
    _, c = np.unique(x, return_counts=True); p = c / c.sum(); return float(-(p * np.log2(p)).sum())


def sh(n2, dy, dx):
    """value dy rows up and dx columns left; outside the field = 0 (causal)"""
    o = np.zeros_like(n2); h, w = n2.shape
    o[dy:, dx:] = n2[:h - dy, :w - dx]; return o


def poly(n2, kh, kv):
    """residual of (1-L)^kh (1-U)^kv, L = one column left, U = one row up"""
    r = n2.copy()
    for _ in range(kh): r = r - sh(r, 0, 1)
    for _ in range(kv): r = r - sh(r, 1, 0)
    return r


bl = numcodecs.Blosc()
for f in sorted(glob.glob("C:/tmp/industry/era5/dl/*.1000000")):
    name = os.path.basename(f).rsplit(".", 1)[0]; v = np.frombuffer(bl.decode(open(f, "rb").read()), "<f4").reshape(721, 1440); N = v.size
    n2 = rules.detect(v)["n"].astype(np.int64).reshape(721, 1440); res = med_resid(n2, False).ravel(); u = zig(res); tok, raw = tokens(u)
    pc = lambda a, **k: 8 * len(standalone.simple_compress(np.ascontiguousarray(a), ChunkConfig(compression_level=8, **k))) / N
    print("%s" % name)
    print("   median residuals: order-0 entropy of the values %.3f | our tokens, no context %.3f | pcodec as it chooses %.3f | pcodec told not to difference %.3f | pcodec, difference order 1 %.3f"
          % (H(res), (ent_bits(tok) + raw.sum()) / N, pc(res), pc(res, delta_spec=DeltaSpec.no_op()), pc(res, delta_spec=DeltaSpec.try_consecutive(1))), flush=True)
    rows = []
    for tag, r in [("median", res)] + [("(1-L)^%d (1-U)^%d" % (kh, kv), poly(n2, kh, kv).ravel()) for kh, kv in ((1, 0), (2, 0), (3, 0), (1, 1), (2, 1), (1, 2), (2, 2), (3, 1), (3, 2))]:
        uu = zig(r); t, rw = tokens(uu); rows.append((cost(uu, 1440)[0] / N, (ent_bits(t) + rw.sum()) / N, pc(r, delta_spec=DeltaSpec.no_op()), tag))
    for c, c0, p, tag in sorted(rows)[:5]: print("   %-18s ours with contexts %.3f | ours no context %.3f | pcodec no differencing %.3f" % (tag, c, c0, p), flush=True)
