"""Optimizer inside the codec, sign-step optimizer (Lion): every step moves each weight by exactly one learning-rate step up or down
(after weight decay). So the change between two checkpoints is 'k net steps' per weight, a small whole number, plus a tiny float-rounding term.
Grid coder: decoder knows the learning-rate schedule and decay; it gets k and the rounding correction d; the new weight is rebuilt bit for bit.
OWN TOY RUN (small transformer, 32-bit weights). Compared with the general fast coder (fastdelta3, from the previous checkpoint)."""
import sys, os, math, subprocess as sp, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "C:/tmp/industry/checkpoints/src")
import optim_toy_model as M
from pcodec import standalone, ChunkConfig
dev = M.dev; tmp = "C:/tmp/industry/checkpoints/out/tmp"; os.makedirs(tmp, exist_ok=True); EXE = "C:/tmp/industry/checkpoints/src/fastdelta3.exe"
BASE_LR, WD, B1, B2 = 3e-5, 1.0, 0.9, 0.99; SAVE = (2000, 2001, 2010, 2100, 3000)
def lr_at(step, sched): return BASE_LR if sched == "constant" else BASE_LR * 0.5 * (1 + math.cos(math.pi * step / 4000))
def train(sched):
    torch.manual_seed(0); m = M.GPT().to(dev); P2 = [p for p in m.parameters() if p.ndim == 2]; P1 = [p for p in m.parameters() if p.ndim != 2]
    g = torch.Generator().manual_seed(1); opt = torch.optim.AdamW(P1, lr=3e-4, betas=(0.9, 0.95), weight_decay=0.0); mom = [torch.zeros_like(p) for p in P2]; ck = {}
    for step in range(1, SAVE[-1] + 1):
        ix = torch.randint(0, len(M.data) - M.CTX - 1, (M.BS,), generator=g)
        x = torch.stack([M.data[i:i + M.CTX] for i in ix]).to(dev); y = torch.stack([M.data[i + 1:i + M.CTX + 1] for i in ix]).to(dev)
        loss = F.cross_entropy(m(x).view(-1, 256), y.view(-1)); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        lr = lr_at(step, sched)
        with torch.no_grad():
            for p, mo in zip(P2, mom):
                u = torch.sign(B1 * mo + (1 - B1) * p.grad); mo.mul_(B2).add_(p.grad, alpha=1 - B2); p.mul_(1 - lr * WD).add_(u, alpha=-lr)
        if step in SAVE: ck[step] = np.concatenate([p.detach().cpu().numpy().ravel() for p in P2]).astype("<f4")
    return ck
def ordi(x):
    b = x.view(np.int32).astype(np.int64); return np.where(b < 0, -(b & 0x7FFFFFFF) - 1, b)
def unordi(o): return np.where(o < 0, ((-(o + 1)) | 0x80000000) - (1 << 32), o).astype(np.int32).view(np.float32)
def ent(x):
    _, c = np.unique(x, return_counts=True); p = c / c.sum(); return float(-(p * np.log2(p)).sum())
def pco(a): return len(standalone.simple_compress(np.ascontiguousarray(a.astype(np.int64)), ChunkConfig(compression_level=8)))
def fast(t, r):
    t.tofile(f"{tmp}/lg_t.bin"); r.tofile(f"{tmp}/lg_r.bin")
    o = sp.run([EXE, "32", f"{tmp}/lg_t.bin", f"{tmp}/lg_r.bin", "-", "-", "4", "1048576", "1"], capture_output=True, text=True).stdout
    assert "BIT-EXACT" in o; return float(dict(x.split("=") for x in o.split() if "=" in x)["pct"]) * 0.32
for sched in ("constant", "cosine"):
    ck = train(sched); w0 = ck[2000]; N = len(w0); print(f"learning rate: {sched}; {N/1e6:.2f} M matrix weights (32-bit)", flush=True)
    for s in (1, 10, 100, 1000):
        w1 = ck[2000 + s]; lrs = [lr_at(t, sched) for t in range(2001, 2001 + s)]
        a = 1.0; lbar = 0.0                                    # w1 ~ w0*a - sum_t lr_t * sign_t * (decay applied after step t)
        for l in lrs: a *= (1 - l * WD); lbar = lbar * (1 - l * WD) + l
        lbar /= s                                              # average effective step
        k = np.rint((w0.astype(np.float64) * a - w1.astype(np.float64)) / lbar).astype(np.int64)
        pred = (w0.astype(np.float64) * a - lbar * k).astype(np.float32); d = ordi(w1) - ordi(pred)
        assert (unordi(ordi(pred) + d).view(np.int32) == w1.view(np.int32)).all()          # exact by construction, checked
        grid_bits = 8 * (pco(k) + pco(d)) / N; fb = fast(w1, w0)
        print(f"  {s:5d} steps apart: general fast coder {fb:5.2f} bits/weight | grid coder {grid_bits:5.2f} bits/weight "
              f"(net steps k: entropy {ent(k):.2f}, range {k.min()}..{k.max()}; rounding term d: entropy {ent(d):.2f}, |d| median {int(np.median(np.abs(d)))}) | {100*(grid_bits/fb-1):+.0f}%", flush=True)
for f in ("lg_t.bin", "lg_r.bin"):
    try: os.remove(f"{tmp}/{f}")
    except OSError: pass
print("LION GRID DONE")
