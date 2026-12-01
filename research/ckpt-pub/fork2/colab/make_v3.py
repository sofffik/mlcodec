"""lossy_gpu3.py = lossy_gpu2.py + two variants with Adafactor-style update clipping (RMS of each tensor's update
capped at 1) and a 12-bit variant that keeps first moments at 8 bits.
  M0clip   no first moments, full second moments, update clipping
  T12clip  12-bit row weights (random rounding) + no first moments + row x column second moments + update clipping
  T12m8    12-bit row weights + first moments at 8 bits + row x column second moments"""
s = open("C:/tmp/ckpt-pub/fork2/colab/lossy_gpu2.py", encoding="utf-8").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:70]; s = s.replace(a, b)
rep('"T16m8": "16+8", "M8": "32+40"}', '"T16m8": "16+8", "M8": "32+40", "M0clip": "32+32", "T12clip": "12+0", "T12m8": "12+8"}')
rep('''def run(cfg, model, W0, variant, seed, steps, evals, val):''', '''CUSTOM = {"M0clip": (False, None), "T12clip": (True, 12)}       # (row x column second moments, weight bits); no first moments, update clipping
def custom_step(ps, cs, lr, wd, b2, gr, fact, wbits, eps=1e-8):
    for p in ps:
        g = p.grad
        if g is None: continue
        st = cs.setdefault(id(p), {"t": 0}); st["t"] += 1; bc = 1 - b2 ** st["t"]; g2 = g * g
        if fact and p.dim() == 2:
            if "r" not in st: st["r"] = torch.zeros(p.shape[0], 1, device=p.device); st["c"] = torch.zeros(1, p.shape[1], device=p.device)
            st["r"].mul_(b2).add_(g2.mean(dim=1, keepdim=True), alpha=1 - b2); st["c"].mul_(b2).add_(g2.mean(dim=0, keepdim=True), alpha=1 - b2)
            vh = st["r"] * st["c"] / st["r"].mean().clamp_min(1e-38)
        else:
            if "v" not in st: st["v"] = torch.zeros_like(p)
            st["v"].mul_(b2).add_(g2, alpha=1 - b2); vh = st["v"]
        u = g / ((vh / bc).sqrt() + eps); u.div_(max(1.0, float(u.pow(2).mean().sqrt())))
        p.data.mul_(1 - lr * wd); p.data.add_(u, alpha=-lr)
        if wbits: row_fixed(p.data, wbits, gr)

def run(cfg, model, W0, variant, seed, steps, evals, val):''')
rep('b1 = 0.0 if variant in ("T16", "T12", "D", "M0") else cfg["b1"]', 'b1 = 0.0 if variant in ("T16", "T12", "D", "M0", "M0clip", "T12clip") else cfg["b1"]; cs = {}')
rep('        opt.step(); opt.zero_grad(set_to_none=True)\n        if sched: sched.step()',
    '        if variant in CUSTOM: custom_step(ps, cs, opt.param_groups[0]["lr"], cfg["wd"], cfg["b2"], gr, *CUSTOM[variant])\n        else: opt.step()\n        opt.zero_grad(set_to_none=True)\n        if sched: sched.step()')
rep('if variant in ("T16", "T12", "W16", "T16m8"):', 'if variant in ("T16", "T12", "W16", "T16m8", "T12m8"):')
rep('row_fixed(p.data, 12 if variant == "T12" else 16, gr)', 'row_fixed(p.data, 12 if variant in ("T12", "T12m8") else 16, gr)')
rep('if variant in ("T16", "T12", "VF", "T16m8") and v.dim() == 2: v.copy_(factored(v))', 'if variant in ("T16", "T12", "VF", "T16m8", "T12m8") and v.dim() == 2: v.copy_(factored(v))')
rep('if variant in ("T16m8", "M8"): cut_bits(st["exp_avg"], 8, gr)', 'if variant in ("T16m8", "M8", "T12m8"): cut_bits(st["exp_avg"], 8, gr)')
open("C:/tmp/ckpt-pub/fork2/colab/lossy_gpu3.py", "w", encoding="utf-8", newline="\n").write(s)
print("written")
