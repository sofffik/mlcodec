p = "big_scratch.py"; s = open(p, encoding="utf-8").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, ("not unique / not found", a[:60]); s = s.replace(a, b)
# known baseline: bitsandbytes AdamW8bit (block-wise dynamic 8-bit m and v, one absmax per 256 values in bnb 0.50)
rep('opt = torch.optim.AdamW(ps, lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)\n',
    'if os.environ.get("ARM", "exact").startswith("D8"):\n'
    '    import bitsandbytes as bnb; opt = bnb.optim.AdamW8bit(ps, lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)\n'
    'else: opt = torch.optim.AdamW(ps, lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)\n')
rep('T12m8e12="WME")[ARM]', 'T12m8e12="WME", D8="", D8b16="B", D8b16s="S", D8w12="W")[ARM]   # D8 = bnb 8-bit m, v; B / S = weights to bf16, nearest / random')
rep('            for st in opt.state.values():\n', '            if "B" in FL:\n'
    '                for p in ps: p.data.copy_(p.data.to(torch.bfloat16).float())\n'
    '            if "S" in FL:\n'
    '                for p in ps: cut_bits(p.data, 7, gr)\n'
    '            for st in (opt.state.values() if any(c in FL for c in "MQVRE") else []):\n')
open(p, "w", encoding="utf-8").write(s); print("patched")
