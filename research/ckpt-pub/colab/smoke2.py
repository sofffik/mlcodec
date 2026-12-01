import os, sys
os.environ["CARD_IMPORT"] = "1"; os.environ["CARD_OUT"] = "C:/tmp/ckpt-pub/colab/smoke2.txt"
sys.path.insert(0, "C:/tmp/ckpt-pub/colab")
import numpy as np, torch, gpu_card2 as g
r = np.random.default_rng(4); base = {"t%d" % i: r.integers(0, 65536, sz).astype(np.uint16) for i, sz in enumerate((70001, 5, (1 << 25) + 3, 333333, 4097))}
def ver(kind):
    out = {}
    for i, (k, b) in enumerate(base.items()):
        o = g.ordn(b).astype(np.int32); q = np.random.default_rng(i)
        if kind == "light": o += (q.random(b.size) < 0.2) * q.choice(np.array([-2, -1, 1, 2]), b.size)
        elif kind == "heavy": o += np.rint(q.standard_normal(b.size) * 60).astype(np.int32)
        elif kind == "mixed": o += np.where(q.random(b.size) < 0.5, 0, np.rint(q.standard_normal(b.size) * (1, 3, 30, 300, 3000)[i]).astype(np.int32))
        if kind != "same" and i == 3: o = g.ordn(b).astype(np.int32)
        out[k] = g.ordn((o & 0xFFFF).astype(np.uint16))
    if kind == "mixed": out["extra"] = np.zeros(1000, np.uint16); out["t4"] = np.zeros(10, np.uint16)
    return out
g.load = lambda repo: (ver(repo), "BF16", [])
n_all = sum(b.size for b in base.values()); g.ONCARD = set(base); g.len_on = n_all; gb = torch.from_numpy(np.concatenate([base[k] for k in base if k in g.ONCARD]).view(np.int16)).to(g.dev)
for kind in ("light", "heavy", "mixed", "same"): g.one(base, gb, kind)
