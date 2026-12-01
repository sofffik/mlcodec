"""Recipe search for torch 2.14's fused AdamW (CUDA) from a sample npz (w0 m0 v0 g w1 m1 v1 sc).
Each line of the update is searched separately, feeding the GPU's own values where a line depends on another one.
usage: search214.py <sample.npz> [stride]"""
import itertools, sys
import numpy as np
S = np.load(sys.argv[1]); K = int(sys.argv[2]) if len(sys.argv) > 2 else 4
w0, m0, v0, g, w1, m1, v1 = (S[k][::K].astype(np.float32) for k in ("w0", "m0", "v0", "g", "w1", "m1", "v1"))
lr, b1, b2, eps, wd = 1e-4, 0.9, 0.95, 1e-8, 0.1
sc = S["sc"] if "sc" in S.files else None
step = None
if sc is not None:                                        # recover the step from the stored float32 bias correction
    for s in range(1, 100000):
        if np.float32(np.sqrt(1 - b2 ** s)) == np.float32(sc[6]): step = s; break
if "step" in S.files: step = int(S["step"])
f32, f64 = np.float32, np.float64
def split(a): c = a * 134217729.0; h = c - (c - a); return h, a - h
def fma64(a, b, c):
    a = np.asarray(a, f64) * np.ones_like(np.asarray(b, f64)); b = np.asarray(b, f64); c = np.asarray(c, f64)
    p = a * b; ah, al = split(a); bh, bl = split(b); e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    s = p + c; bb = s - p; err = (p - (s - bb)) + (c - bb); return s + (err + e)
def fmaf(a, b, c): return (np.asarray(a, f64) * np.asarray(b, f64) + np.asarray(c, f64)).astype(f32)
def rate(a, b): return 100.0 * np.mean(np.asarray(a, f32).view(np.int32) == b.view(np.int32))
print("%d values, step %s" % (w0.size, step))
G, M, V, W = g.astype(f64), m0.astype(f64), v0.astype(f64), w0.astype(f64)
fb1, fc1, fb2, fc2 = f32(b1), f32(1 - b1), f32(b2), f32(1 - b2)
mc = {"double fma(b1,m,(1-b1)g)  [2.5.1]": fma64(b1, M, (1 - b1) * G).astype(f32),
      "float lerp fma(1-b1, g-m, m)": fmaf(fc1, (g - m0).astype(f32), m0),
      "float fma(b1, m, (1-b1)*g)": fmaf(fb1, m0, (fc1 * g).astype(f32)),
      "float fma(1-b1, g, b1*m)": fmaf(fc1, g, (fb1 * m0).astype(f32)),
      "float plain b1*m + (1-b1)*g": ((fb1 * m0).astype(f32) + (fc1 * g).astype(f32)).astype(f32),
      "float lerp other branch": (g - ((g - m0).astype(f32) * f32(1 - fc1)).astype(f32)).astype(f32),
      "float fma(-b1... ) g + b1*(m-g)": fmaf(fb1, (m0 - g).astype(f32), g),
      "double plain": (b1 * M + (1 - b1) * G).astype(f32)}
vc = {"double fma(b2,v,(1-b2)g g)  [2.5.1]": fma64(b2, V, (1 - b2) * G * G).astype(f32),
      "float fma(b2, v, (1-b2)*g*g)": fmaf(fb2, v0, ((fc2 * g).astype(f32) * g).astype(f32)),
      "float fma((1-b2)*g, g, b2*v)": fmaf((fc2 * g).astype(f32), g, (fb2 * v0).astype(f32)),
      "float fma(1-b2, g*g, b2*v)": fmaf(fc2, (g * g).astype(f32), (fb2 * v0).astype(f32)),
      "float lerp(v, g*g, 1-b2) fma": fmaf(fc2, ((g * g).astype(f32) - v0).astype(f32), v0),
      "float plain": ((fb2 * v0).astype(f32) + ((fc2 * g).astype(f32) * g).astype(f32)).astype(f32),
      "double plain": (b2 * V + (1 - b2) * G * G).astype(f32)}
for k, x in sorted(mc.items(), key=lambda kv: -rate(kv[1], m1)): print("   m %-40s %8.4f%%" % (k, rate(x, m1)))
for k, x in sorted(vc.items(), key=lambda kv: -rate(kv[1], v1)): print("   v %-40s %8.4f%%" % (k, rate(x, v1)))
if step:
    bc1d, bc2d = 1 - b1 ** step, 1 - b2 ** step
    wc = {}
    for wdk, ssk, denk, upk in itertools.product(("double", "float", "float fma"), ("float(lr/bc1)", "lr/bc1 double"), ("double eps", "float"), ("float", "fma", "double")):
        p1 = (W - (lr * wd) * W).astype(f32) if wdk == "double" else (w0 - (f32(lr * wd) * w0).astype(f32)).astype(f32) if wdk == "float" else fmaf(f32(-lr * wd), w0, w0)
        bc2s = f32(np.sqrt(bc2d))
        den = ((np.sqrt(v1) / bc2s).astype(f64) + eps).astype(f32) if denk == "double eps" else ((np.sqrt(v1) / bc2s).astype(f32) + f32(eps)).astype(f32)
        if ssk == "float(lr/bc1)":
            ss = f32(lr / f64(f32(bc1d)))
            u = ((ss * m1).astype(f32) / den).astype(f32)
            w = (p1 - u).astype(f32) if upk == "float" else fmaf(f32(-1.0), u, p1) if upk == "fma" else (p1.astype(f64) - u.astype(f64)).astype(f32)
        else:
            ssd = lr / bc1d
            if upk == "fma": w = fma64(-ssd, (m1 / den).astype(f64), p1.astype(f64)).astype(f32)
            elif upk == "double": w = (p1.astype(f64) - ssd * m1.astype(f64) / den.astype(f64)).astype(f32)
            else: w = (p1 - f32(ssd) * (m1 / den).astype(f32)).astype(f32)
        wc["wd %s | step %s | denom %s | update %s" % (wdk, ssk, denk, upk)] = w
    for k, x in sorted(wc.items(), key=lambda kv: -rate(kv[1], w1))[:6]: print("   w (given GPU m, v) %-60s %8.4f%%" % (k, rate(x, w1)))
