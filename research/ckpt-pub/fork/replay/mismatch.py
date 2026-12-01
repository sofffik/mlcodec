"""Where do the remaining mismatches of the best recipes sit? Tries finer variants of the m and v lines.
usage: mismatch.py <capture dir> <fused|foreach>"""
import json, os, sys
import numpy as np, torch
D, KIND = sys.argv[1], sys.argv[2]; K = 7
meta = json.load(open(os.path.join(D, "meta.json"))); hp = meta["hp"]; lr, (b1, b2), eps, wd = hp["lr"], hp["betas"], hp["eps"], hp["weight_decay"]
t = sorted(int(f[2:-4]) for f in os.listdir(D) if f.startswith("g_"))[0]
f32, f64 = np.float32, np.float64
def ld(k, s): return np.load(os.path.join(D, "%s_%d.npy" % (k, s)), mmap_mode="r")[::K].copy()
m0, v0, m1, v1 = ld("m", t - 1), ld("v", t - 1), ld("m", t), ld("v", t)
g = torch.from_numpy(ld("g", t)).view(torch.bfloat16).float().numpy(); G = g.astype(f64)
def split(a):                                              # Veltkamp split of float64 into two 26-bit halves
    c = a * 134217729.0; h = c - (c - a); return h, a - h
def fma64(a, b, c):                                        # float64 fused multiply-add via error-free transforms (Dekker)
    a = np.asarray(a, f64) * np.ones_like(np.asarray(b, f64)); b = np.asarray(b, f64); c = np.asarray(c, f64)
    p = a * b; ah, al = split(a); bh, bl = split(b); e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    s = p + c; bb = s - p; err = (p - (s - bb)) + (c - bb)
    return s + (err + e)
def fmaf(a, b, c): return (np.asarray(a, f64) * np.asarray(b, f64) + np.asarray(c, f64)).astype(f32)
def rate(a, b): return "%.3f%%" % (100.0 * np.mean(a.view(np.int32) == b.view(np.int32)))
M = {"double, no fma": (b1 * m0.astype(f64) + (1 - b1) * G).astype(f32),
     "double, fma(b1, m, (1-b1)g)": fma64(b1, m0.astype(f64), (1 - b1) * G).astype(f32),
     "double, fma(1-b1, g, b1 m)": fma64(1 - b1, G, b1 * m0.astype(f64)).astype(f32),
     "float, fma(b1, m, (1-b1)g)": fmaf(f32(b1), m0, (f32(1 - b1) * g).astype(f32)),
     "float, fma(1-b1, g, b1 m)": fmaf(f32(1 - b1), g, (f32(b1) * m0).astype(f32)),
     "float lerp fma": fmaf(f32(1 - b1), (g - m0).astype(f32), m0)}
V = {"double, no fma": (b2 * v0.astype(f64) + (1 - b2) * G * G).astype(f32),
     "double, fma(b2, v, (1-b2)g g)": fma64(b2, v0.astype(f64), (1 - b2) * G * G).astype(f32),
     "double, fma((1-b2)g, g, b2 v)": fma64((1 - b2) * G, G, b2 * v0.astype(f64)).astype(f32),
     "double, fma((1-b2)g, g, b2 v) inner fma": fma64((1 - b2) * G, G, b2 * v0.astype(f64)).astype(f32),
     "float, fma((1-b2)g, g, b2 v)": fmaf((f32(1 - b2) * g).astype(f32), g, (f32(b2) * v0).astype(f32)),
     "float, v*b2 then fma": fmaf((f32(1 - b2) * g).astype(f32), g, (v0 * f32(b2)).astype(f32))}
print("%s, step %d, %d values" % (KIND, t, m0.size))
for k, x in M.items(): print("   m %-40s %s" % (k, rate(x, m1)))
for k, x in V.items(): print("   v %-40s %s" % (k, rate(x, v1)))
best = max(M, key=lambda k: np.mean(M[k].view(np.int32) == m1.view(np.int32))); x = M[best]; bad = x.view(np.int32) != m1.view(np.int32)
print("   m best = %s; its %d misses: grad == 0 in %.1f%%, |m1| < 1e-30 in %.1f%%, ulp distance 1 in %.1f%%" % (
    best, bad.sum(), 100 * np.mean(g[bad] == 0), 100 * np.mean(np.abs(m1[bad]) < 1e-30), 100 * np.mean(np.abs(x[bad].view(np.int32).astype(np.int64) - m1[bad].view(np.int32)) == 1)))
best = max(V, key=lambda k: np.mean(V[k].view(np.int32) == v1.view(np.int32))); x = V[best]; bad = x.view(np.int32) != v1.view(np.int32)
print("   v best = %s; its %d misses: grad == 0 in %.1f%%, v1 subnormal in %.1f%%, ulp distance 1 in %.1f%%" % (
    best, bad.sum(), 100 * np.mean(g[bad] == 0), 100 * np.mean((v1[bad] != 0) & (np.abs(v1[bad]) < 1.1754944e-38)), 100 * np.mean(np.abs(x[bad].view(np.int32).astype(np.int64) - v1[bad].view(np.int32)) == 1)))
