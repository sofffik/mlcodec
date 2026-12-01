"""Does repeating the optimizer's own float32 multiplication K times predict untouched second moments exactly?
Compares, for K = 1, 10, 40 steps: plain reference, one float64 multiplication by beta2**K, K float32 multiplications."""
import copy, sys
import numpy as np, torch
sys.path.insert(0, "C:/tmp/mlcodec-pkg")
import mlcodec
torch.manual_seed(0)
V, D = 20000, 64
emb = torch.nn.Embedding(V, D); lin = torch.nn.Linear(D, 256)
opt = torch.optim.AdamW(list(emb.parameters()) + list(lin.parameters()), lr=1e-3, betas=(0.9, 0.999))
g = torch.Generator().manual_seed(1)
def steps(k):
    for _ in range(k):
        ids = torch.randint(0, V // 2, (256,), generator=g)                 # half of the rows are never used; each step touches about 1% of the rest
        lin(emb(ids)).pow(2).mean().backward(); opt.step(); opt.zero_grad()
def v(): return opt.state[emb.weight]["exp_avg_sq"].numpy().copy().ravel()
steps(300); v0 = v(); out = {}
done = 0
for K in (1, 10, 40):
    steps(K - done); done = K; v1 = v()
    p64 = (v0.astype(np.float64) * 0.999 ** K).astype(np.float32)
    p32 = v0.copy(); b = np.float32(0.999)
    for _ in range(K): p32 *= b
    nz = v1 != 0
    def pct(ref): return 100.0 * len(mlcodec.compress(v1, ref, level=1)) / v1.nbytes
    print("K=%2d  zeros %.1f%%  | exact match among non-zero values: float64 power %.1f%%, repeated float32 %.1f%% | size: plain %.2f%%  float64 power %.2f%%  repeated float32 %.2f%%" % (
        K, 100 * np.mean(~nz), 100 * np.mean(p64[nz] == v1[nz]), 100 * np.mean(p32[nz] == v1[nz]), pct(v0), pct(p64), pct(p32)))

# first moments: m is updated by lerp_(grad, 1 - beta1) in current torch, by mul_(beta1).add_(grad, alpha=1 - beta1) in older ones
torch.manual_seed(0); emb = torch.nn.Embedding(V, D); lin = torch.nn.Linear(D, 256)
opt = torch.optim.AdamW(list(emb.parameters()) + list(lin.parameters()), lr=1e-3, betas=(0.9, 0.999)); g = torch.Generator().manual_seed(1)
def m(): return opt.state[emb.weight]["exp_avg"].numpy().copy().ravel()
steps(300); m0 = m(); done = 0
print("torch", torch.__version__)
for K in (1, 10, 40):
    steps(K - done); done = K; m1 = m()
    p64 = (m0.astype(np.float64) * 0.9 ** K).astype(np.float32)
    pm = m0.copy(); b = np.float32(0.9)
    for _ in range(K): pm *= b
    pl = m0.copy(); w = np.float32(1 - 0.9)
    for _ in range(K): pl = pl + w * (np.float32(0) - pl)
    nz = m1 != 0
    def pct(ref): return 100.0 * len(mlcodec.compress(m1, ref, level=1)) / m1.nbytes
    print("m  K=%2d  zeros %.1f%% | exact among non-zero: float64 power %.1f%%, repeated multiply %.1f%%, repeated lerp %.1f%% | size: plain %.2f%%  power %.2f%%  multiply %.2f%%  lerp %.2f%%" % (
        K, 100 * np.mean(~nz), 100 * np.mean(p64[nz] == m1[nz]), 100 * np.mean(pm[nz] == m1[nz]), 100 * np.mean(pl[nz] == m1[nz]), pct(m0), pct(p64), pct(pm), pct(pl)))
    pf = m0.copy(); w64 = float(np.float32(1 - 0.9))
    for _ in range(K): pf = (pf.astype(np.float64) - w64 * pf.astype(np.float64)).astype(np.float32)
    w2 = np.float32(1 - 0.9); pg = m0.copy()
    for _ in range(K): pg = pg - w2 * pg
    print("      fused form %.1f%% exact, size %.2f%% | m - w*m form %.1f%% exact, size %.2f%%" % (100 * np.mean(pf[nz] == m1[nz]), pct(pf), 100 * np.mean(pg[nz] == m1[nz]), pct(pg)))
