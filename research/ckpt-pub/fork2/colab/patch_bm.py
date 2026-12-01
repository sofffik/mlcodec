p = "big_scratch.py"; s = open(p, encoding="utf-8").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, ("not unique / not found", a[:70]); s = s.replace(a, b)
# D = m stored in bitsandbytes' block-wise dynamic 8-bit format (its own quantize_blockwise, one absmax per 256 values)
rep('D8w12="W")[ARM]', 'D8w12="W", T12b8e12="WDE")[ARM]   # D = m in bnb block-wise dynamic 8 bit (bnb\'s own functions)')
rep('VMB = dict(VE11=3, VE12=4, T12m8e12=4)', 'VMB = dict(VE11=3, VE12=4, T12m8e12=4, T12b8e12=4)')
rep('            for st in (opt.state.values() if any(c in FL for c in "MQVRE") else []):\n',
    '            for st in (opt.state.values() if any(c in FL for c in "MQVRED") else []):\n'
    '                if "D" in FL:\n'
    '                    import bitsandbytes.functional as BF; m_ = st["exp_avg"]; q_, qs_ = BF.quantize_blockwise(m_, blocksize=256); m_.copy_(BF.dequantize_blockwise(q_, qs_))\n')
open(p, "w", encoding="utf-8").write(s); print("patched")
