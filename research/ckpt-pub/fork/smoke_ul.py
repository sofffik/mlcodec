"""Local smoke test of ulpack_rows.py's pair() on small made-up checkpoints (bfloat16 .bin, float16 safetensors, float32 .bin)."""
import os, sys, types, tempfile
import numpy as np, torch
sys.path.insert(0, sys.argv[1])                                               # an installed copy of mlcodec
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "payload_ul", "ulpack_rows.py"), encoding="utf-8").read().split('print("mlcodec %s; torch')[0]
sys.argv = ["ulpack_rows.py", "none", tempfile.mkdtemp()]
ns = {"__name__": "smoke"}; exec(compile(src, "ulpack_rows_head", "exec"), ns)
d = sys.argv[2]; g = torch.Generator().manual_seed(0)
a = {"w1": torch.randn(300, 400, generator=g) * 0.02, "w2": torch.randn(70000, generator=g) * 0.02, "ids": torch.arange(10)}
b = {k: (v * 1.0007 + torch.randn(v.shape, generator=g) * 1e-5 if v.is_floating_point() else v) for k, v in a.items()}
for dt, name in ((torch.bfloat16, "bf"), (torch.float32, "f32")):
    torch.save({k: (v.to(dt) if v.is_floating_point() else v) for k, v in a.items()}, os.path.join(d, name + "_a.bin")); torch.save({k: (v.to(dt) if v.is_floating_point() else v) for k, v in b.items()}, os.path.join(d, name + "_b.bin"))
    r = ns["pair"](os.path.join(d, name + "_a.bin"), os.path.join(d, name + "_b.bin"), name, (.5, .6, .7, .8), zipnn=True, four=True); ns["mean"]([r], [(.5, .6, .7, .8)], name)
from safetensors.torch import save_file
save_file({k: v.to(torch.float16) for k, v in a.items() if v.is_floating_point()}, os.path.join(d, "h_a.safetensors")); save_file({k: v.to(torch.float16) for k, v in b.items() if v.is_floating_point()}, os.path.join(d, "h_b.safetensors"))
ns["pair"](os.path.join(d, "h_a.safetensors"), os.path.join(d, "h_b.safetensors"), "float16 safetensors")
