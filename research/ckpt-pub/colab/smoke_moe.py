import os, sys, runpy, numpy as np
sys.path.insert(0, "C:/tmp/mlcodec-pkg")
os.environ["MOE_OUT"] = "C:/tmp/ckpt-pub/colab/smoke_moe.txt"
import types
r = np.random.default_rng(1)
def mk(arr):
    b = arr.astype(np.uint16).tobytes(); mm = np.frombuffer(b, np.uint8); return (mm, 0, len(b), "BF16")
base = {}; moe = {}
for L in range(2):
    for nm in ("gate_proj", "up_proj", "down_proj"): base["model.layers.%d.mlp.%s.weight" % (L, nm)] = r.integers(0, 65536, 50000).astype(np.uint16)
    base["model.layers.%d.self_attn.q_proj.weight" % L] = r.integers(0, 65536, 30000).astype(np.uint16)
for L in range(2):
    for e in range(4):
        for w, nm in (("w1", "gate_proj"), ("w3", "up_proj"), ("w2", "down_proj")):
            b = base["model.layers.%d.mlp.%s.weight" % (L, nm)]; o = (b ^ np.where(b >> 15, 0x7FFF, 0)).astype(np.int32)
            o += (r.random(b.size) < 0.5) * r.integers(-3, 4, b.size) * (e + 1)
            o &= 0xFFFF; moe["model.layers.%d.block_sparse_moe.experts.%d.%s.weight" % (L, e, w)] = (o.astype(np.uint16) ^ np.where(o.astype(np.uint16) >> 15, 0x7FFF, 0).astype(np.uint16))
    moe["model.layers.%d.self_attn.q_proj.weight" % L] = base["model.layers.%d.self_attn.q_proj.weight" % L].copy()
    moe["model.layers.%d.block_sparse_moe.gate.weight" % L] = r.integers(0, 65536, 4096).astype(np.uint16)
src = open("C:/tmp/ckpt-pub/colab/moe_delta.py", encoding="utf-8").read()
src = src.replace("t0 = time.time(); moe, mk = load(moe_repo); base, bk = load(base_repo)", "t0 = time.time(); moe, mk = FAKE_MOE, 'BF16'; base, bk = FAKE_BASE, 'BF16'")
sys.argv = ["x", "fake-moe", "fake-base"]
exec(compile(src, "moe_delta.py", "exec"), {"__name__": "__main__", "FAKE_MOE": {k: mk(v) for k, v in moe.items()}, "FAKE_BASE": {k: mk(v) for k, v in base.items()}})
