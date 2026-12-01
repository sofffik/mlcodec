# laptop check of the ladder packing used by gpu_kernel.py: decode it in NumPy exactly as the kernels do
import numpy as np, types, sys
src = open("C:/tmp/ckpt-pub/colab/gpu_kernel.py", encoding="utf-8").read()
src = src.split("@triton.jit")[0] + "\n" + src[src.index("def ordn"):src.index("def switch")]
src = src.replace("import numpy as np, torch, triton, triton.language as tl", "import numpy as np")
src = src.replace('dev = torch.device("cuda"); BLK = 1024', "BLK = 1024")
src = src.replace("torch.from_numpy(codes).to(dev), torch.from_numpy(offs).to(dev)", "codes, offs").replace("torch.from_numpy(cur.astype(np.int16)).to(dev)", "cur.astype(np.int16)")
g = {}; exec(src, g)
def dec(codes, offs, nxt, n, W):
    per = 8 // W; i = np.arange(n); c = (codes[i // per].astype(np.int32) >> ((i % per) * W)) & ((1 << W) - 1)
    if W == 1: esc = c == 1; v = np.zeros(n, np.int32)
    elif W == 2: esc = c == 3; v = np.where(c == 1, 1, np.where(c == 2, -1, 0))
    elif W == 4: esc = c == 15; v = c - 7
    else: esc = c == 128; v = np.where(c >= 128, c - 256, c)
    out = v.copy(); b = i // 1024
    rank = np.zeros(n, np.int64)
    for blk in range((n + 1023) // 1024):
        s = slice(blk * 1024, min(n, blk * 1024 + 1024)); e = esc[s]; rank[s] = np.cumsum(e) - 1
    idx = offs[b] + rank; out[esc] = nxt[idx[esc]]
    return out.astype(np.int16)
r = np.random.default_rng(2)
for trial in range(6):
    n = int(r.integers(1, 300000)); d = np.zeros(n, np.int16); k = r.random(n) < r.random()
    d[k] = r.choice(np.array([-30000, -300, -9, -2, -1, 1, 2, 7, 8, 127, 128, 32000]), int(k.sum())).astype(np.int16)
    for ws in g["LADDERS"]:
        levels, top = g["build"](d, ws); nxt = top
        for w, nn, codes, offs in reversed(levels[1:]): nxt = dec(codes, offs, nxt, nn, w)
        w, nn, codes, offs = levels[0]; got = dec(codes, offs, nxt, nn, w)
        assert np.array_equal(got, d), (trial, ws)
print("ladder packing decodes exactly for all 15 ladders on 6 random cases")
