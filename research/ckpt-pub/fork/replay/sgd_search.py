"""Exact float recipe of torch's CUDA SGD (momentum, optional Nesterov, weight decay), foreach and fused, from GPU captures.
usage: sgd_search.py <capture dir>"""
import itertools, json, os, sys
import numpy as np, torch
D = sys.argv[1]; meta = json.load(open(os.path.join(D, "meta.json"))); hp = meta["hp"]; K = 5
lr, mom, wd, nest, damp = hp["lr"], hp["momentum"], hp["weight_decay"], hp["nesterov"], hp["dampening"]
f32, f64 = np.float32, np.float64
def ld(k, s): return np.load(os.path.join(D, "%s_%d.npy" % (k, s)), mmap_mode="r")[::K].copy()
def fmaf(a, b, c): return (np.asarray(a, f64) * np.asarray(b, f64) + np.asarray(c, f64)).astype(f32)
t = 22; p0, b0, p1, b1 = ld("w", t - 1), ld("m", t - 1), ld("w", t), ld("m", t)
g = torch.from_numpy(ld("g", t)).view(torch.bfloat16).float().numpy()
def rate(a, b): return 100.0 * np.mean(a.view(np.int32) == b.view(np.int32))
res = []
for wdf, bf, nf, pf in itertools.product(("plain", "fma"), ("mul_then_add", "fma(mom,b,g)", "fma(1-d,g,b*mom)"), ("plain", "fma"), ("plain", "fma")):
    gw = (g + (f32(wd) * p0).astype(f32)).astype(f32) if wdf == "plain" else fmaf(f32(wd), p0, g)
    if bf == "mul_then_add": bb = ((b0 * f32(mom)).astype(f32) + (f32(1 - damp) * gw).astype(f32)).astype(f32)
    elif bf == "fma(mom,b,g)": bb = fmaf(f32(mom), b0, (f32(1 - damp) * gw).astype(f32))
    else: bb = fmaf(f32(1 - damp), gw, (b0 * f32(mom)).astype(f32))
    if nest: g2 = (gw + (f32(mom) * bb).astype(f32)).astype(f32) if nf == "plain" else fmaf(f32(mom), bb, gw)
    else: g2 = bb
    pp = (p0 + (f32(-lr) * g2).astype(f32)).astype(f32) if pf == "plain" else fmaf(f32(-lr), g2, p0)
    res.append((rate(pp, p1), rate(bb, b1), wdf, bf, nf if nest else "-", pf))
res.sort(reverse=True)
print("%s (%s), step %d, %d sampled values; best recipes (weights %%, buffer %%, weight decay, buffer, nesterov, update):" % (meta.get("kind"), "fused" if meta["fused"] else "foreach", t, p0.size))
for r in res[:4]: print("   w %8.4f%%  buf %8.4f%%  | wd %-5s | buf %-16s | nesterov %-5s | update %s" % r)
