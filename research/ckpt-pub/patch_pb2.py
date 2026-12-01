p = "C:/tmp/ckpt-pub/payload/paper_bench.py"; s = open(p, encoding="utf-8").read()
old = """        r = ref[k]
        if v.dtype != r.dtype or v.dtype not in (torch.float32, torch.float16, torch.bfloat16): continue"""
new = """        r = ref[k]
        if v.dtype not in (torch.float32, torch.float16, torch.bfloat16) or r.dtype not in (torch.float32, torch.float16, torch.bfloat16): continue
        if v.dtype != r.dtype:                                # as served: both in the base's 16-bit type (round to nearest even)
            to = r.dtype if r.dtype != torch.float32 else torch.bfloat16
            v = v.to(to); r = r.to(to)"""
assert old in s; s = s.replace(old, new)
open(p, "w", encoding="utf-8", newline="\n").write(s)
import ast; ast.parse(s); print("ok")
