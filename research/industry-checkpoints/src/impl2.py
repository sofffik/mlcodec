"""Thread 1, round 2: IMPLEMENT Sofi's motion ideas with research concepts, real coded bytes (ckc verifies every value bit-exact).
Real run: Pythia-14m step 142000 -> 143000 (and 141000 as second reference). Side information is counted.
 v (Adam second moment): row x column motion model (Adafactor's factorisation applied to the CHANGE of v).
 m (Adam first moment): shared directions (truncated SVD, factors as float16) + scale context from the already-decoded v.
 w (weights): two-reference motion with a learned coefficient; optimizer-informed prediction (measured, coded if useful)."""
import sys, json, numpy as np
sys.path.insert(0, "C:/tmp/industry/checkpoints/src")
from ckio import *
import bench
TL = py_tensors(); T = bench.tens_flat(TL); RAW = 56229888
def per_tensor(flat_arr): return [(n, flat_arr[o:o + int(np.prod(s))].reshape(s)) for n, o, s in TL]
def join(parts): return np.concatenate([p.ravel() for p in parts]).astype("<f4")
res = {}
def rec(key, nbytes, side=0):
    res[key] = nbytes + side; print(f"{key:66s} {100 * (nbytes + side) / RAW:6.2f}% of raw  (side info {side / 1e3:.0f} kB)", flush=True)

# ---------------- second moment v ----------------
v2, v3 = py_load(142000, "v"), py_load(143000, "v")
rec("v single ZipNN", bench.zipnn_single(v3.tobytes(), "float32")[0])
rec("v | previous v (ULPack style)", bench.ckc(v3, v2, T, "U")[0])
rec("v | previous v (own contexts 11)", bench.ckc(v3, v2, T, 11)[0])
preds, side = [], 0
for (n, A), (_, B) in zip(per_tensor(v2), per_tensor(v3)):
    A64 = A.astype(np.float64); B64 = B.astype(np.float64)
    r = (B64.sum(1) / A64.sum(1)).astype(np.float32).astype(np.float64); c0 = (A64 * r[:, None])
    c = (B64.sum(0) / c0.sum(0)).astype(np.float32).astype(np.float64)                       # row factors, then column factors
    preds.append((A64 * r[:, None] * c[None, :]).astype(np.float32)); side += 4 * (len(r) + len(c))
pv = join(preds)
for mode in ("U", 11):
    rec(f"v | previous v x row and column motion factors ({mode})", bench.ckc(v3, pv, T, mode)[0], side)
preds, side = [], 0                                                                         # Adafactor alone, no previous checkpoint
for (_, B) in per_tensor(v3):
    B64 = B.astype(np.float64); r = B64.sum(1).astype(np.float32).astype(np.float64); c = B64.sum(0).astype(np.float32).astype(np.float64)
    preds.append((r[:, None] * c[None, :] / r.sum()).astype(np.float32)); side += 4 * (len(r) + len(c))
rec("v | rank-1 row x column model only (Adafactor), own 11", bench.ckc(v3, join(preds), T, 11)[0], side)
best_v_pred = pv

# ---------------- first moment m ----------------
m2, m3 = py_load(142000, "m"), py_load(143000, "m")
rec("m single ZipNN", bench.zipnn_single(m3.tobytes(), "float32")[0])
rec("m | previous m (own 11)", bench.ckc(m3, m2, T, 11)[0])
X = np.clip(np.round(2 * np.log2(np.sqrt(v3.astype(np.float64)) + 1e-30)) + 140, 0, 255).astype(np.uint8)   # scale of m from decoded v (half-octaves)
rec("m | no reference, scale context from v (mode 4)", bench.ckc(m3, None, T, 4, X=X)[0])
ps = (np.sqrt(v3.astype(np.float64)) * 0.25).astype(np.float32)                              # prediction = +scale: the coder then knows the magnitude
shares = {}
for r in (0, 4, 16, 32):
    preds, side = [], 0
    for (n, B) in per_tensor(m3):
        if r == 0: preds.append(np.zeros_like(B)); continue
        U, S, Vt = np.linalg.svd(B.astype(np.float64), full_matrices=False); k = min(r, len(S) - 1)
        Uq = (U[:, :k] * S[:k]).astype(np.float16); Vq = Vt[:k].astype(np.float16)
        preds.append((Uq.astype(np.float32) @ Vq.astype(np.float32)).astype(np.float32)); side += 2 * (Uq.size + Vq.size)
        shares.setdefault(r, []).append((float((S[:k] ** 2).sum() / (S ** 2).sum()), B.size))
    if r:
        sh = sum(a * b for a, b in shares[r]) / sum(b for _, b in shares[r])
        rec(f"m | top-{r} shared directions (energy share {100 * sh:.0f}%), own 1", bench.ckc(m3, join(preds), T, 1)[0], side)
        rec(f"m | top-{r} shared directions + scale context from v (5)", bench.ckc(m3, join(preds), T, 5, X=X)[0], side)

# ---------------- weights w ----------------
w1, w2, w3 = py_load(141000), py_load(142000), py_load(143000)
rec("w single ZipNN", bench.zipnn_single(w3.tobytes(), "float32")[0])
rec("w | previous w (ULPack style)", bench.ckc(w3, w2, T, "U")[0])
rec("w | previous w (own 11)", bench.ckc(w3, w2, T, 11)[0])
preds, side, info = [], 0, []
for (n, A1), (_, A2), (_, A3), (_, M3), (_, V3) in zip(per_tensor(w1), per_tensor(w2), per_tensor(w3), per_tensor(m3), per_tensor(v3)):
    a1, a2, a3 = (x.astype(np.float64).ravel() for x in (A1, A2, A3))
    u = (M3.astype(np.float64) / (np.sqrt(V3.astype(np.float64)) + 1e-8)).ravel()            # last Adam step direction (from the target's own optimizer state)
    F = np.stack([a2, a2 - a1, u], 1); coef, *_ = np.linalg.lstsq(F, a3, rcond=None); coef = coef.astype(np.float32).astype(np.float64)
    d = a3 - a2; rho_t = np.corrcoef(a2 - a1, d)[0, 1]; rho_u = np.corrcoef(u, d)[0, 1]; info.append((n, d.size, rho_t, rho_u, coef))
    preds.append((F @ coef).astype(np.float32).reshape(A3.shape)); side += 12
N = sum(i[1] for i in info)
print("   weights: correlation of the change with the previous change %.3f, with the last optimizer step direction %.3f (weighted)" % (sum(i[1] * i[2] for i in info) / N, sum(i[1] * i[3] for i in info) / N))
for mode in ("U", 11):
    rec(f"w | learned motion: a*w_prev + b*(w_prev - w_prev2) + c*optimizer step ({mode})", bench.ckc(w3, join(preds), T, mode)[0], side)

bw = min(v for k, v in res.items() if k.startswith("w |")); bm = min(v for k, v in res.items() if k.startswith("m ")); bv = min(v for k, v in res.items() if k.startswith("v "))
old = res["w | previous w (ULPack style)"] + min(res["m single ZipNN"], res["m | previous m (own 11)"]) + res["v | previous v (ULPack style)"]
single = res["w single ZipNN"] + res["m single ZipNN"] + res["v single ZipNN"]
print(f"\nWHOLE training checkpoint: single-file {100 * single / (3 * RAW):.1f}% of raw; existing difference method {100 * old / (3 * RAW):.1f}%; with the motion models {100 * (bw + bm + bv) / (3 * RAW):.1f}%  ({100 * ((bw + bm + bv) / old - 1):+.1f}% vs existing difference, {100 * ((bw + bm + bv) / single - 1):+.1f}% vs single-file)")
json.dump(res, open("C:/tmp/industry/checkpoints/out/impl2.json", "w"), indent=1)
print("IMPL2 DONE")
