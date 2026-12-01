"""Which exact floating-point recipe reproduces the GPU's AdamW step? Candidates written with numpy float32 / float64
ops only (fmaf emulated as float32(float64(a) * float64(b) + float64(c)), exact up to a 2^-29-rare double rounding).
Prints the exact-match rate of w, m, v against the GPU state for each recipe, next to torch's CPU single-tensor AdamW.
usage: formula_search.py <capture dir> <fused|foreach> [sample stride]"""
import json, os, sys
import numpy as np, torch
D, KIND = sys.argv[1], sys.argv[2]; K = int(sys.argv[3]) if len(sys.argv) > 3 else 7
meta = json.load(open(os.path.join(D, "meta.json"))); hp = meta["hp"]; lr, (b1, b2), eps, wd = hp["lr"], hp["betas"], hp["eps"], hp["weight_decay"]
steps = sorted(int(f[2:-4]) for f in os.listdir(D) if f.startswith("g_"))
f32, f64 = np.float32, np.float64
def ld(k, s): return np.load(os.path.join(D, "%s_%d.npy" % (k, s)), mmap_mode="r")[::K].copy()
def fmaf(a, b, c): return (a.astype(f64) * b.astype(f64) + np.asarray(c, f64)).astype(f32)
def rate(a, b): return 100.0 * np.mean(a.view(np.int32) == b.view(np.int32))
for t in steps[:2]:
    w0, m0, v0, w1, m1, v1 = ld("w", t - 1), ld("m", t - 1), ld("v", t - 1), ld("w", t), ld("m", t), ld("v", t)
    g = torch.from_numpy(ld("g", t)).view(torch.bfloat16).float().numpy()
    s = json.load(open(os.path.join(D, "s_%d.json" % (t - 1))))["step"] + 1           # step count used in this update
    print("step %d, %d sampled values, %s AdamW on the GPU" % (t, w0.size, KIND))
    # torch CPU single-tensor reference (what the earlier experiments used)
    p = torch.from_numpy(w0.copy()).requires_grad_(); o = torch.optim.AdamW([p], foreach=False, fused=False, **hp)
    o.state[p] = {"step": torch.tensor(float(s - 1)), "exp_avg": torch.from_numpy(m0.copy()), "exp_avg_sq": torch.from_numpy(v0.copy())}; p.grad = torch.from_numpy(g.copy()); o.step()
    print("   torch CPU single-tensor   w %6.2f%%  m %6.2f%%  v %6.2f%%" % (rate(p.detach().numpy(), w1), rate(o.state[p]["exp_avg"].numpy(), m1), rate(o.state[p]["exp_avg_sq"].numpy(), v1)))
    R = {}
    # recipe D: double intermediates, as in torch's fused CUDA kernel (lr, betas, eps, weight_decay are doubles there)
    p1 = (w0.astype(f64) - (lr * wd) * w0.astype(f64)).astype(f32)
    md = (b1 * m0.astype(f64) + (1 - b1) * g.astype(f64)).astype(f32)
    vd = (b2 * v0.astype(f64) + (1 - b2) * g.astype(f64) * g.astype(f64)).astype(f32)
    bc1 = f32(1 - b1 ** s); bc2s = f32(np.sqrt(1 - b2 ** s)); ss = f32(lr / f64(bc1))
    den = ((np.sqrt(vd) / bc2s).astype(f64) + eps).astype(f32)
    R["D: doubles, fused-kernel order"] = ((p1 - (ss * md) / den).astype(f32), md, vd)
    # recipe Dm: same, but the update uses (step_size * m) in float then / denom then subtract  (already) ; variant with p1 in float
    p1f = (w0 - f32(lr * wd) * w0).astype(f32)
    R["D with float weight decay"] = ((p1f - (ss * md) / den).astype(f32), md, vd)
    # recipe F: all float32, plain (no fma), foreach op order
    c1, c2 = f32(1 - b1), f32(1 - b2)
    pf = (w0 * f32(1 - lr * wd)).astype(f32)
    mf = (m0 + c1 * (g - m0)).astype(f32)                                             # lerp, weight < 0.5 branch
    vf = ((v0 * f32(b2)) + (c2 * g) * g).astype(f32)
    bc2s_f = f32((1 - b2 ** s) ** 0.5); step_size = f32(-(lr / (1 - b1 ** s)))
    denf = ((np.sqrt(vf) / bc2s_f) + f32(eps)).astype(f32)
    R["F: float32, no fma, foreach order"] = ((pf + step_size * (mf / denf)).astype(f32), mf, vf)
    # recipe FF: float32 with fma where a CUDA compiler would contract  (lerp, addcmul, addcdiv)
    mff = fmaf(np.full_like(m0, c1), (g - m0).astype(f32), m0)
    vff = fmaf((c2 * g).astype(f32), g, (v0 * f32(b2)).astype(f32))
    denff = ((np.sqrt(vff) / bc2s_f) + f32(eps)).astype(f32)
    R["FF: float32 with fma, foreach order"] = (fmaf(np.full_like(pf, step_size), (mff / denff).astype(f32), pf), mff, vff)
    for k, (rw, rm, rv) in R.items():
        print("   %-26s w %6.2f%%  m %6.2f%%  v %6.2f%%" % (k, rate(rw, w1), rate(rm, m1), rate(rv, v1)))
    # isolate the weight formula: feed the GPU's own m and v into the recipes
    den_true = ((np.sqrt(v1) / bc2s).astype(f64) + eps).astype(f32)
    print("   weight formula alone, given the GPU's m and v:  D %6.2f%%   D-float-decay %6.2f%%" % (rate((p1 - (ss * m1) / den_true).astype(f32), w1), rate((p1f - (ss * m1) / den_true).astype(f32), w1)))
