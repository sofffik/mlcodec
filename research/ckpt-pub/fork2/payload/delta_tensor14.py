"""Run 13 = post-mortem of run g11: the prediction (measured / predicted = 75 at lr 1e-5) did not hold at lr 3e-5,
where the mean jump at the same size came out ~0. Is that the noise of only 3 random roundings? Here: 12 roundings and a
larger held-out set, only at the point where the jump is measurable.
Original description: The fix for run g9 ('estimate in advance what training needs'). g9 chose a rounding step for every WEIGHT from the
optimizer's second moments and failed: for weights the recent batches did not use, v is ~0, the step became enormous,
and the held-out text needed those weights. Here the step is chosen per TENSOR, from the AVERAGE sensitivity of the
tensor, so one unused row cannot blow it up, and the cost is one number per tensor in the file.
Rate-distortion rule: damage ~ sum_t n_t F_t q_t^2 / 12 must be small, bits ~ -log2 q_t per weight; the cheapest split
of a damage budget gives q_t proportional to 1 / sqrt(F_t) (equal slope). F_t is the mean squared gradient of tensor t,
from (a) the optimizer's v (free), (b) 32 extra training batches at the checkpoint ('calibration', costs 32 backward
passes). Compared at equal size with the uniform step, and the predicted damage with the measured one, at two learning
rates: if the ratio measured / predicted stays put, the damage of a given file size is known before rounding."""
import copy, os, sys, time, urllib.request
import numpy as np, torch
SMOKE = bool(os.environ.get("SMOKE"))
torch.set_num_threads(os.cpu_count())
B1, B2, EPS, WD = 0.9, 0.999, 1e-8, 0.01
if SMOKE:
    class _M(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.embed_in = torch.nn.Embedding(2000, 64); s.mlp = torch.nn.Linear(64, 64); s.final_layer_norm = torch.nn.LayerNorm(64); s.embed_out = torch.nn.Linear(64, 2000)
        def forward(s, x, labels=None):
            o = s.embed_out(s.final_layer_norm(torch.tanh(s.mlp(s.embed_in(x))))); r = type("R", (), {})(); r.loss = torch.nn.functional.cross_entropy(o[:, :-1].reshape(-1, 2000), labels[:, 1:].reshape(-1)); return r
    torch.manual_seed(0); model = _M(); z = np.random.default_rng(0).zipf(1.2, 60000); ids = torch.from_numpy(np.minimum(z - 1, 1999).astype(np.int64)); LRS = [1e-3]
    QU = [1e-4, 3e-4, 1e-3]; Q0 = [1e-4, 3e-4, 1e-3, 3e-3]; NCAL = 8
else:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    MNAME = os.environ.get("MODEL", "EleutherAI/pythia-70m"); tok = AutoTokenizer.from_pretrained(MNAME); model = AutoModelForCausalLM.from_pretrained(MNAME).float(); print("model", MNAME)
    text = urllib.request.urlopen("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt", timeout=60).read().decode()
    ids = tok(text, return_tensors="pt").input_ids[0]; LRS = [float(x) for x in os.environ.get("LRS", "1e-5,3e-5").split(",")]
    QU = [float(x) for x in os.environ.get('QU', '1e-3').split(',')]; Q0 = [float(x) for x in os.environ.get('QU', '1e-3').split(',')]; NCAL = 32
model.train(); NB, L = 2, 64
cut = int(len(ids) * 0.9); train_ids, val_ids = ids[:cut], ids[cut:]
gv = torch.Generator().manual_seed(99)
val = [torch.stack([val_ids[o:o + L] for o in torch.randint(0, len(val_ids) - L - 1, (8,), generator=gv)]) for _ in range(4 if SMOKE else int(os.environ.get('NVAL', '40')))]
PUBLIC = copy.deepcopy(model.state_dict())
def batch(g):
    off = torch.randint(0, len(train_ids) - L - 1, (NB,), generator=g); return torch.stack([train_ids[o:o + L] for o in off])
def step(opt, g):
    x = batch(g); loss = model(x, labels=x).loss; loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
def val_loss(w):
    model.load_state_dict(w); model.eval()
    with torch.no_grad(): v = float(np.mean([float(model(x, labels=x).loss) for x in val]))
    model.train(); return v
def calib(w, seed):                                    # mean squared gradient per tensor over NCAL fresh TRAINING batches (never the held-out text)
    model.load_state_dict(w); g = torch.Generator().manual_seed(seed); acc = {n: 0.0 for n, p in model.named_parameters() if p.requires_grad}
    for _ in range(NCAL):
        x = batch(g); model.zero_grad(set_to_none=True); model(x, labels=x).loss.backward()
        for n, p in model.named_parameters():
            if p.grad is not None: acc[n] += float((p.grad.double() ** 2).mean())
    model.zero_grad(set_to_none=True); return {n: v / NCAL for n, v in acc.items()}
T0 = time.time(); WARM, HOP = (30, 15) if SMOKE else (int(os.environ.get('WARM', '300')), int(os.environ.get('HOP', '100')))
for LR in LRS:
    model.load_state_dict(PUBLIC); ps = [p for p in model.parameters() if p.requires_grad]; names = {id(p): n for n, p in model.named_parameters()}
    opt = torch.optim.AdamW(ps, lr=LR, betas=(B1, B2), eps=EPS, weight_decay=WD); g = torch.Generator().manual_seed(1)
    for _ in range(WARM): step(opt, g)
    W = [copy.deepcopy(model.state_dict())]; V = []
    for _ in range(3):
        for _ in range(HOP): step(opt, g)
        W.append(copy.deepcopy(model.state_dict())); V.append({names[id(p)]: float(opt.state[p]["exp_avg_sq"].double().mean()) for p in ps})
    keys = list(V[0].keys()); n = sum(W[0][k].numel() for k in keys); lw3 = val_loss(W[3])
    t1 = time.time(); C = [calib(W[h], 500 + h) for h in range(3)]; tcal = time.time() - t1
    print("\n================ learning rate %g (%.0f s) ================" % (LR, time.time() - T0))
    print("chain of 3 changes of %d steps; held-out loss at the last checkpoint %.4f; calibration: %d batches per checkpoint, %.0f s for all three" % (HOP, lw3, NCAL, tcal))
    spread = sorted(C[0][k] for k in keys); print("mean squared gradient per tensor (calibration), smallest / median / largest: %.2e / %.2e / %.2e" % (spread[0], spread[len(spread) // 2], spread[-1]))
    def chain(qfun, seed):
        gen = torch.Generator().manual_seed(seed); R = copy.deepcopy(W[0]); ent = 0.0
        for h in (1, 2, 3):
            for k in keys:
                q = qfun(h, k); x = (W[h][k].double() - R[k].double()) / q
                kq = torch.floor(x + torch.rand(x.shape, generator=gen, dtype=torch.float64)); R[k] = (R[k].double() + kq * q).float()
                a = kq.reshape(-1)[::4].numpy().astype(np.int64); _, c = np.unique(a, return_counts=True); p = c / a.size; ent += float(-(p * np.log2(p)).sum()) * W[h][k].numel()
        pred = 0.5 * sum(C[2][k] * float(((R[k].double() - W[3][k].double()) ** 2).sum()) for k in keys)    # 1/2 sum F_t err^2, F from calibration
        return val_loss(R) - lw3, pred, ent / n / 3
    rows = []
    def report(label, qfun):
        res = [chain(qfun, s) for s in range(1, 4 if SMOKE else 1 + int(os.environ.get('NROUND', '12')))]; j = float(np.mean([r[0] for r in res])); se = float(np.std([r[0] for r in res], ddof=1) / np.sqrt(len(res))); pr = float(np.mean([r[1] for r in res])); b = res[0][2]
        rows.append((label, b, j, pr))
        print("   %-40s %5.2f bits/weight/change (%4.1f%% of 32)   jump %+.5f +- %.5f (standard error) [%s]   predicted 1/2 sum F err^2 = %.2e   ratio %.0f" % (label, b, 100 * b / 32, j, se, " ".join("%+.4f" % r[0] for r in res), pr, j / pr if pr else float("nan")), flush=True)
    print("   rule                                     size                                  measured jump, mean over 3 random roundings")
    for q in QU: report("uniform step %.0e" % q, lambda h, k, q=q: q)
    for src, F in (("optimizer's v", lambda h, k: V[h - 1][k]), ("calibration", lambda h, k: C[h - 1][k])):
        med = {h: float(np.median([max(F(h, k), 1e-30) for k in keys])) for h in (1, 2, 3)}
        for q0 in Q0: report("per tensor from %s, median step %.0e" % (src, q0), lambda h, k, q0=q0, F=F, med=med: float(np.clip(q0 * np.sqrt(med[h] / max(F(h, k), 1e-30)), 1e-7, 1e-1)))
    print("   ratio measured / predicted for jumps above 0.002 (the noise of the measurement): %s" % ", ".join("%s %.2g" % (r[0].replace("per tensor from ", "").replace(", median step", " @"), r[2] / r[3]) for r in rows if r[2] > 0.002 and r[3] > 0) or "none above 0.002")
print("\ntotal %.0f s" % (time.time() - T0))
