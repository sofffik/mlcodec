"""Thread 1, round 3 (after round 2's motion models gained only 0.4%): fix and bound.
 v: log-domain shrinkage regression  log2 v ~ a*log2 v_prev + b*log2(row x column model) + c  (multiplicative noise -> log domain;
    shrinkage lowers noise gain), zero rows handled. Real coded bytes via ckc.
 m: how many bits does the exponent cost once the coder knows sqrt(v)? (entropy estimate, calibrated against ZipNN's real bytes)
 Floors: bits per value that are pure noise (mantissa bits below the size of the unpredictable part)."""
import sys, json, numpy as np
sys.path.insert(0, "C:/tmp/industry/checkpoints/src")
from ckio import *
import bench
TL = py_tensors(); T = bench.tens_flat(TL); RAW = 56229888
def per_tensor(a): return [(n, a[o:o + int(np.prod(s))].reshape(s)) for n, o, s in TL]
def join(parts): return np.concatenate([p.ravel() for p in parts]).astype("<f4")
v2, v3, m3 = py_load(142000, "v"), py_load(143000, "v"), py_load(143000, "m")
print(f"zeros: v_prev {100*(v2==0).mean():.2f}%  v {100*(v3==0).mean():.2f}%  m {100*(m3==0).mean():.2f}%   unchanged v {100*(v2==v3).mean():.2f}%")
# ---- v: log-domain regression ----
preds, side = [], 0; tiny = 1e-45
for (n, A), (_, B) in zip(per_tensor(v2), per_tensor(v3)):
    A64, B64 = A.astype(np.float64), B.astype(np.float64)
    r = B64.sum(1).astype(np.float32).astype(np.float64); c = B64.sum(0).astype(np.float32).astype(np.float64); side += 4 * (len(r) + len(c)) + 12
    rc = r[:, None] * c[None, :] / max(r.sum(), tiny); ok = (A64 > 0) & (B64 > 0) & (rc > 0)
    X = np.stack([np.log2(A64[ok]), np.log2(rc[ok]), np.ones(ok.sum())], 1); y = np.log2(B64[ok])
    co, *_ = np.linalg.lstsq(X, y, rcond=None); co = co.astype(np.float32).astype(np.float64)
    P = A64.copy(); P[ok] = 2.0 ** (X @ co); preds.append(P.astype(np.float32))
    if B.size > 1e6: print(f"   {n[11:40]:30s} log2 v ~ {co[0]:.3f}*log2 v_prev + {co[1]:.3f}*log2(row x col) + {co[2]:.2f};  residual std {np.std(y - X @ co):.3f} bits (previous alone {np.std(y - X[:, 0]):.3f})")
pv = join(preds)
a = bench.ckc(v3, v2, T, 11)[0]; b = bench.ckc(v3, pv, T, 11)[0]; cU = bench.ckc(v3, pv, T, "U")[0]
print(f"v | previous v (own 11): {100*a/RAW:.2f}% of raw;  v | log-domain shrinkage of previous v and row x column model: own 11 {100*(b+side)/RAW:.2f}%, ULPack-style {100*(cU+side)/RAW:.2f}%  (side {side/1e3:.0f} kB)")
# ---- m: exponent given sqrt(v) (estimate) ----
u = m3.view(np.uint32); e = ((u >> 23) & 0xFF).astype(np.int64); sgn = (u >> 31).astype(np.int64); top = ((u >> 15) & 0xFF).astype(np.int64)
ev = np.round(0.5 * np.log2(np.maximum(v3.astype(np.float64), 1e-300))).astype(np.int64) + 127
H_e = ent(np.bincount(e)); off = np.clip(e - ev + 32, 0, 63); H_e_v = cond_ent(np.clip(ev, 0, 255), off)
H_s = ent(np.bincount(sgn)); H_top = ent(np.bincount(top)); H_top_e = cond_ent(off, top, 256)
z = 8 * bench.zipnn_single(m3.tobytes(), "float32")[0] / m3.size
print(f"m: ZipNN real {z:.2f} bits/value. Estimate without context: sign {H_s:.3f} + exponent {H_e:.3f} + top 8 mantissa bits {H_top:.3f} + 15 raw = {H_s+H_e+H_top+15:.2f}")
print(f"m: with exponent coded given sqrt(v): exponent {H_e_v:.3f} (top mantissa given offset {H_top_e:.3f}) -> {H_s+H_e_v+min(H_top,H_top_e)+15:.2f} bits = {100*(H_s+H_e_v+min(H_top,H_top_e)+15)/32:.1f}% of raw (estimate; ZipNN {100*z/32:.1f}%)")
# ---- floor of the whole checkpoint ----
w = json.load(open("C:/tmp/industry/checkpoints/out/impl2.json"))
bw = min(x for k, x in w.items() if k.startswith("w |")); floor_m = (H_s + H_e_v + min(H_top, H_top_e) + 15) / 32 * RAW
best_v = min(a, b + side, cU + side)
tot_now = bw + min(w["m single ZipNN"], w["m | previous m (own 11)"]) + a; tot_new = bw + floor_m + best_v
print(f"WHOLE checkpoint: round-2 best {100*tot_now/(3*RAW):.2f}% of raw -> with these two {100*tot_new/(3*RAW):.2f}% ({100*(tot_new/tot_now-1):+.1f}%); weights-only bound from the helper's analysis: 21.16 bits = 66.1% vs coded {100*bw/RAW:.1f}%")
print("IMPL3 DONE")
