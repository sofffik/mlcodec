p = "big_scratch.py"; s = open(p, encoding="utf-8").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, ("not unique / not found", a[:70]); s = s.replace(a, b)
# D4 arms: the SHIPPED 4-bit Adam states of torchao (AdamW4bit); weights stay fp32 in this harness and are rounded to
# bf16 by our own random rounding (flag S), exactly as in D8b16s - torchao's own bf16_stochastic_round only acts on bf16 params.
rep('if os.environ.get("ARM", "exact").startswith("D8"):\n',
    'if os.environ.get("ARM", "exact").startswith("D4"):\n'
    '    try: from torchao.optim import AdamW4bit\n'
    '    except ImportError: from torchao.prototype.low_bit_optim import AdamW4bit\n'
    '    opt = AdamW4bit(ps, lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)\n'
    'elif os.environ.get("ARM", "exact").startswith("D8"):\n')
rep('D8w12="W", D8w10="W", D8w8="W",', 'D8w12="W", D8w10="W", D8w8="W", D4b16s="S",')
open(p, "w", encoding="utf-8").write(s); print("patched")
