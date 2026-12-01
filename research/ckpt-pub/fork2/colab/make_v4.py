"""lossy_gpu4.py = lossy_gpu3.py + Sofi's idea (2026-11-26): keep the first moments at the start, then drop them.
  T12mom200 / T12mom400   12-bit row weights + row x column second moments; first moments kept (float32) for the
                          first 200 / 400 steps, then switched off (beta1 -> 0; their memory could be freed)
  mom400                  exact weights and full second moments; first moments only for the first 400 steps"""
s = open("C:/tmp/ckpt-pub/fork2/colab/lossy_gpu3.py", encoding="utf-8").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:70]; s = s.replace(a, b)
rep('"T12clip": "12+0", "T12m8": "12+8"}', '"T12clip": "12+0", "T12m8": "12+8", "T12mom200": "12+32 then 12+0", "T12mom400": "12+32 then 12+0", "mom400": "32+64 then 32+32"}\nSWITCH = {"T12mom200": 200, "T12mom400": 400, "mom400": 400}')
rep('        opt.zero_grad(set_to_none=True)\n        if sched: sched.step()',
    '        opt.zero_grad(set_to_none=True)\n        if sched: sched.step()\n        if variant in SWITCH and s + 1 == SWITCH[variant]:\n            for gp in opt.param_groups: gp["betas"] = (0.0, cfg["b2"])')
rep('if variant in ("T16", "T12", "W16", "T16m8", "T12m8"):', 'if variant in ("T16", "T12", "W16", "T16m8", "T12m8", "T12mom200", "T12mom400"):')
rep('row_fixed(p.data, 12 if variant in ("T12", "T12m8") else 16, gr)', 'row_fixed(p.data, 12 if variant in ("T12", "T12m8", "T12mom200", "T12mom400") else 16, gr)')
rep('if variant in ("T16", "T12", "VF", "T16m8", "T12m8") and v.dim() == 2: v.copy_(factored(v))', 'if variant in ("T16", "T12", "VF", "T16m8", "T12m8", "T12mom200", "T12mom400") and v.dim() == 2: v.copy_(factored(v))')
open("C:/tmp/ckpt-pub/fork2/colab/lossy_gpu4.py", "w", encoding="utf-8", newline="\n").write(s)
print("written")
