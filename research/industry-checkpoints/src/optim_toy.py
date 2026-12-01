"""Sofi: "there are better optimizers than Adam" -> does the optimizer decide how compressible the motion between checkpoints is?
OWN TOY RUN (clearly not a production model): a small character-level transformer trained on Python standard-library source text,
same seed and data order, four optimizers. Checkpoints at steps 1900, 2000, 2001, 2010, 2100, 3100.
For each optimizer and spacing: real coded size (ckc ULPack-style and own mode 11, bit-exact), ZipNN single-file size,
share of the change in the top-8 shared directions, correlation of consecutive changes, exact-repeat share, and a grid test."""
import sys, os, glob, json, math, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, "C:/tmp/industry/checkpoints/src")
import bench
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(2)
# ---- data: bytes of the Python standard library sources (offline) ----
buf = bytearray()
for p in sorted(glob.glob(os.path.join(os.path.dirname(os.__file__), "*.py"))):
    buf += open(p, "rb").read()
    if len(buf) > 6_000_000: break
data = torch.tensor(np.frombuffer(bytes(buf), np.uint8).astype(np.int64))
CTX, BS, D, L, H = 128, 48, 128, 4, 4
class Block(nn.Module):
    def __init__(s):
        super().__init__(); s.n1 = nn.LayerNorm(D); s.qkv = nn.Linear(D, 3 * D, bias=False); s.proj = nn.Linear(D, D, bias=False)
        s.n2 = nn.LayerNorm(D); s.fc = nn.Linear(D, 4 * D, bias=False); s.out = nn.Linear(4 * D, D, bias=False)
    def forward(s, x):
        B, T, _ = x.shape; q, k, v = s.qkv(s.n1(x)).view(B, T, 3, H, D // H).permute(2, 0, 3, 1, 4)
        x = x + s.proj(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D))
        return x + s.out(F.gelu(s.fc(s.n2(x))))
class GPT(nn.Module):
    def __init__(s):
        super().__init__(); s.emb = nn.Embedding(256, D); s.pos = nn.Embedding(CTX, D); s.blocks = nn.ModuleList(Block() for _ in range(L))
        s.nf = nn.LayerNorm(D); s.head = nn.Linear(D, 256, bias=False)
    def forward(s, i):
        x = s.emb(i) + s.pos(torch.arange(i.shape[1], device=i.device))
        for b in s.blocks: x = b(x)
        return s.head(s.nf(x))
def ns_orth(G, steps=5):                       # Newton-Schulz orthogonalisation (Muon); my simple implementation
    a, b, c = 3.4445, -4.7750, 2.0315; X = G / (G.norm() + 1e-7); tr = X.shape[0] > X.shape[1]
    if tr: X = X.T
    for _ in range(steps):
        A = X @ X.T; B = b * A + c * A @ A; X = a * X + B @ X
    return X.T if tr else X
LION_LR = 3e-5
def run(opt_name):
    torch.manual_seed(0); np.random.seed(0); m = GPT().to(dev); P2 = [p for p in m.parameters() if p.ndim == 2]; P1 = [p for p in m.parameters() if p.ndim != 2]
    g = torch.Generator().manual_seed(1)
    if opt_name == "AdamW": opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)
    elif opt_name == "SGD-momentum": opt = torch.optim.SGD(m.parameters(), lr=0.05, momentum=0.9, nesterov=True, weight_decay=1e-4)
    else:
        opt = torch.optim.AdamW(P1, lr=3e-4, betas=(0.9, 0.95), weight_decay=0.0); mom = [torch.zeros_like(p) for p in P2]
    ck = {}; st = {}; losses = []
    for step in range(1, 3101):
        ix = torch.randint(0, len(data) - CTX - 1, (BS,), generator=g)
        x = torch.stack([data[i:i + CTX] for i in ix]).to(dev); y = torch.stack([data[i + 1:i + CTX + 1] for i in ix]).to(dev)
        loss = F.cross_entropy(m(x).view(-1, 256), y.view(-1)); opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        with torch.no_grad():
            if opt_name == "Lion":                               # Chen et al. 2023: sign of interpolated momentum, decoupled decay
                lr, wd, b1, b2 = LION_LR, 1.0, 0.9, 0.99
                for p, mo in zip(P2, mom):
                    u = torch.sign(b1 * mo + (1 - b1) * p.grad); mo.mul_(b2).add_(p.grad, alpha=1 - b2); p.mul_(1 - lr * wd).add_(u, alpha=-lr)
            elif opt_name == "Muon":                             # orthogonalised momentum for matrices
                lr, b = 0.02, 0.95
                for p, mo in zip(P2, mom):
                    mo.mul_(b).add_(p.grad); p.add_(ns_orth(mo) * max(1.0, p.shape[0] / p.shape[1]) ** 0.5, alpha=-lr)
        losses.append(loss.item())
        if step in (1900, 2000, 2001, 2010, 2100, 3100):
            ck[step] = [p.detach().cpu().numpy().astype("<f4").copy() for p in P2]
            if opt_name == "AdamW":
                s = opt.state_dict()["state"]; ids = [i for i, p in enumerate(m.parameters()) if p.ndim == 2]
                st[step] = ([s[i]["exp_avg"].cpu().numpy().astype("<f4").copy() for i in ids], [s[i]["exp_avg_sq"].cpu().numpy().astype("<f4").copy() for i in ids])
    return ck, st, float(np.mean(losses[:50])), float(np.mean(losses[-100:]))
def flat(L): return np.concatenate([a.ravel() for a in L])
def code(tgt, ref, shapes):
    T = [(int(np.prod(s)), int(s[-1])) for s in shapes]; t = flat(tgt); r = flat(ref)
    return bench.ckc(t, r, T, "U")[0], bench.ckc(t, r, T, 11)[0]
out = {}
print(f"device {dev}; text {len(data)/1e6:.1f} MB", flush=True)
for name in ("AdamW", "SGD-momentum", "Lion", "Muon"):
    t0 = time.time(); ck, st, l0, l1 = run(name); shapes = [a.shape for a in ck[2000]]; n = sum(a.size for a in ck[2000])
    zs = bench.zipnn_single(flat(ck[2000]).tobytes(), "float32")[0]
    row = {"loss_start": l0, "loss_end": l1, "weights": n, "single_bits": 8 * zs / n, "train_s": time.time() - t0}
    for s in (1, 10, 100, 1100):
        tg, rf = ck[2000 + s], ck[2000]; u, o = code(tg, rf, shapes)
        d = [a.astype(np.float64) - b.astype(np.float64) for a, b in zip(tg, rf)]
        same = sum(int((a == b).sum()) for a, b in zip(tg, rf)) / n
        top8 = sum((np.linalg.svd(x, compute_uv=False)[:8] ** 2).sum() for x in d) / max(1e-300, sum((x * x).sum() for x in d))
        rel = np.median(np.abs(flat(d)) / (np.abs(flat(rf).astype(np.float64)) + 1e-30))
        row[f"s{s}"] = {"ulpack_bits": 8 * u / n, "own_bits": 8 * o / n, "same": same, "top8": float(top8), "median_rel_change": float(rel)}
    d0 = flat([a.astype(np.float64) - b.astype(np.float64) for a, b in zip(ck[2000], ck[1900])]); d1 = flat([a.astype(np.float64) - b.astype(np.float64) for a, b in zip(ck[2100], ck[2000])])
    row["corr_consecutive_100"] = float((d0 * d1).sum() / math.sqrt((d0 * d0).sum() * (d1 * d1).sum()))
    if name == "Lion":                                           # grid test: is the change an integer number of lr steps (after decay)?
        for s in (1, 10):
            r = (flat(ck[2000 + s]).astype(np.float64) - flat(ck[2000]).astype(np.float64) * (1 - LION_LR) ** s) / LION_LR
            row[f"grid_s{s}"] = float((np.abs(r - np.round(r)) < 0.05).mean())
    if name == "AdamW":                                          # optimizer state: first and second moments given the previous checkpoint
        for s in (1, 10, 100):
            for k, nm in ((0, "m"), (1, "v")):
                u, o = code(st[2000 + s][k], st[2000][k], shapes); row[f"{nm}_s{s}"] = {"ulpack_bits": 8 * u / n, "own_bits": 8 * o / n}
        row["m_single"] = 8 * bench.zipnn_single(flat(st[2000][0]).tobytes(), "float32")[0] / n; row["v_single"] = 8 * bench.zipnn_single(flat(st[2000][1]).tobytes(), "float32")[0] / n
    out[name] = row; json.dump(out, open("C:/tmp/industry/checkpoints/out/optim_toy.json", "w"), indent=1)
    print(name, json.dumps(row), flush=True)
print("OPTIM TOY DONE")
