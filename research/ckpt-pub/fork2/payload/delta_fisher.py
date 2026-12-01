"""Run g8 showed: rounding the change between checkpoints costs nothing up to an ABSOLUTE step of 1e-4 and breaks at
3e-4, at both learning rates - a cliff, not the q^2 law I expected. Small jumps had random signs: for small errors
the first-order term (gradient x error) dominates and is random. So here:
  1. errors are made by random rounding with 3 different seeds and the jump is averaged (the random term cancels);
  2. the step is chosen PER WEIGHT from the optimizer's second moments: q_i = c / sqrt(v_i). Adam's v estimates the
     squared gradient, a stand-in for the curvature, so the expected damage is about sum_i v_i E[err_i^2] / 2 =
     n c^2 / 12 (random rounding: E[err^2] = q^2/6) - known BEFORE rounding. Weights where the loss is flat get
     coarse steps, sensitive ones fine steps. v is taken as row x column values, as the small optimizer state stores it.
Compared at equal size: uniform step vs per-weight step; and predicted vs measured damage."""
import copy, os, sys, time, urllib.request
import numpy as np, torch
SMOKE = bool(os.environ.get("SMOKE"))
torch.set_num_threads(os.cpu_count())
B1, B2, EPS, WD = 0.9, 0.999, 1e-8, 0.01
if SMOKE:
    class _M(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.e = torch.nn.Embedding(2000, 64); s.h = torch.nn.Linear(64, 64); s.l = torch.nn.Linear(64, 2000)
        def forward(s, x, labels=None):
            o = s.l(torch.tanh(s.h(s.e(x)))); r = type("R", (), {})(); r.loss = torch.nn.functional.cross_entropy(o[:, :-1].reshape(-1, 2000), labels[:, 1:].reshape(-1)); return r
    torch.manual_seed(0); model = _M(); z = np.random.default_rng(0).zipf(1.2, 60000); ids = torch.from_numpy(np.minimum(z - 1, 1999).astype(np.int64)); LRS = [1e-3]
    QU = [1e-5, 1e-4, 1e-3]; CS = [1e-6, 1e-5, 1e-4, 1e-3]
else:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m"); model = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-70m").float()
    text = urllib.request.urlopen("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt", timeout=60).read().decode()
    ids = tok(text, return_tensors="pt").input_ids[0]; LRS = [1e-5, 3e-5]
    QU = [3e-5, 1e-4, 2e-4, 3e-4]; CS = [3e-8, 1e-7, 3e-7, 1e-6, 3e-6]
model.train(); NB, L = 2, 64
cut = int(len(ids) * 0.9); train_ids, val_ids = ids[:cut], ids[cut:]
gv = torch.Generator().manual_seed(99)
val = [torch.stack([val_ids[o:o + L] for o in torch.randint(0, len(val_ids) - L - 1, (8,), generator=gv)]) for _ in range(4 if SMOKE else 16)]
PUBLIC = copy.deepcopy(model.state_dict())
def step(opt, g):
    off = torch.randint(0, len(train_ids) - L - 1, (NB,), generator=g); x = torch.stack([train_ids[o:o + L] for o in off])
    loss = model(x, labels=x).loss; loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
def val_loss(w):
    model.load_state_dict(w); model.eval()
    with torch.no_grad(): v = float(np.mean([float(model(x, labels=x).loss) for x in val]))
    model.train(); return v
def factored(v):
    if v.dim() != 2: return v
    r = v.mean(dim=1, keepdim=True); c = v.mean(dim=0, keepdim=True); return r * c / v.mean().clamp_min(1e-38)
T0 = time.time(); WARM, HOP = (30, 15) if SMOKE else (300, 100)
for LR in LRS:
    model.load_state_dict(PUBLIC); ps = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(ps, lr=LR, betas=(B1, B2), eps=EPS, weight_decay=WD); g = torch.Generator().manual_seed(1)
    names = {id(p): n for n, p in model.named_parameters()}
    for _ in range(WARM): step(opt, g)
    W = [copy.deepcopy(model.state_dict())]; V = []
    for _ in range(3):
        for _ in range(HOP): step(opt, g)
        W.append(copy.deepcopy(model.state_dict())); V.append({names[id(p)]: opt.state[p]["exp_avg_sq"].clone() for p in ps})
    keys = list(V[0].keys()); n = sum(W[0][k].numel() for k in keys)
    lw = [val_loss(w) for w in W]
    print("\n================ learning rate %g (%.0f s) ================" % (LR, time.time() - T0))
    print("held-out loss at the four checkpoints (every %d steps): %s; one step moved it by about %.5f" % (HOP, "  ".join("%.4f" % x for x in lw), abs(lw[-1] - lw[0]) / (3 * HOP)))
    def chain(qfun, seed):
        gen = torch.Generator().manual_seed(seed); R = copy.deepcopy(W[0]); bits = []
        for h in (1, 2, 3):
            ent = 0.0
            for k in keys:
                q = qfun(h, k); x = (W[h][k].double() - R[k].double()) / q
                kq = torch.floor(x + torch.rand(x.shape, generator=gen, dtype=torch.float64)); R[k] = (R[k].double() + kq * q).float()
                a = kq.reshape(-1)[::4].numpy().astype(np.int64); _, c = np.unique(a, return_counts=True); p = c / a.size; ent += float(-(p * np.log2(p)).sum()) * W[h][k].numel()
            bits.append(ent / n)
        pred = 0.5 * sum(float((V[2][k].double() * (R[k].double() - W[3][k].double()) ** 2).sum()) for k in keys)   # 1/2 sum v err^2, true v
        return val_loss(R) - lw[3], pred, float(np.mean(bits))
    print("   rule            parameter   size (bits/weight/change, %% of 32)   loss jump: mean over 3 roundings [each]   1/2 sum v err^2   in advance: n c^2/12")
    for q in QU:
        res = [chain(lambda h, k, q=q: q, s) for s in (1, 2, 3)]; j = [r[0] for r in res]
        print("   uniform step    q=%.0e      %5.2f  %5.1f%%                       %+.5f [%s]   %.2e" % (q, res[0][2], 100 * res[0][2] / 32, np.mean(j), " ".join("%+.5f" % x for x in j), np.mean([r[1] for r in res])), flush=True)
    for c in CS:
        def qf(h, k, c=c): return c / torch.sqrt(factored(V[h - 1][k].double()).clamp_min(1e-30))
        res = [chain(qf, s) for s in (1, 2, 3)]; j = [r[0] for r in res]
        print("   per weight      c=%.0e      %5.2f  %5.1f%%                       %+.5f [%s]   %.2e          %.2e" % (c, res[0][2], 100 * res[0][2] / 32, np.mean(j), " ".join("%+.5f" % x for x in j), np.mean([r[1] for r in res]), n * c * c / 12), flush=True)
print("\ntotal %.0f s" % (time.time() - T0))
