"""A checkpoint stored as 'what changed since the previous one', rounded to a fraction of ONE TRAINING STEP.
Adam moves every weight by about the learning rate per step, whatever the weight's size. So the change between two
checkpoints can be rounded to q = eps x learning rate and the error is known in advance: eps steps' worth per weight.
For two learning rates: train, take checkpoint 0, train 100 more steps, take checkpoint 1. Rebuild checkpoint 1 from
checkpoint 0 + rounded change, resume training, compare the held-out loss with an exact resume (same data order).
  e025 / e1 / e4 / e16   change rounded to 1/4, 1, 4, 16 learning rates; optimizer state exact
  pkg    change rounded to 1 learning rate, no first moments, second moments rebuilt from row x column values
Size = entropy of the rounded change in bits per weight (what an entropy coder needs), of 96 raw bits per weight.
If the rule is right, the same eps must cost about the same number of steps at both learning rates."""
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
    torch.manual_seed(0); model = _M(); z = np.random.default_rng(0).zipf(1.2, 60000); ids = torch.from_numpy(np.minimum(z - 1, 1999).astype(np.int64)); LRS = [1e-3, 1e-2]
else:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m"); model = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-70m").float()
    text = urllib.request.urlopen("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt", timeout=60).read().decode()
    ids = tok(text, return_tensors="pt").input_ids[0]; LRS = [1e-5, 1e-4]
model.train(); NB, L = 2, 64
cut = int(len(ids) * 0.9); train_ids, val_ids = ids[:cut], ids[cut:]
gv = torch.Generator().manual_seed(99)
val = [torch.stack([val_ids[o:o + L] for o in torch.randint(0, len(val_ids) - L - 1, (8,), generator=gv)]) for _ in range(4 if SMOKE else 12)]
PUBLIC = copy.deepcopy(model.state_dict())
def new_opt(lr): return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, betas=(B1, B2), eps=EPS, weight_decay=WD)
def step(opt, g):
    off = torch.randint(0, len(train_ids) - L - 1, (NB,), generator=g); x = torch.stack([train_ids[o:o + L] for o in off])
    loss = model(x, labels=x).loss; loss.backward(); opt.step(); opt.zero_grad(set_to_none=True); return float(loss)
def val_loss():
    model.eval()
    with torch.no_grad(): v = float(np.mean([float(model(x, labels=x).loss) for x in val]))
    model.train(); return v
def factored(v):
    r = v.mean(dim=1, keepdim=True); c = v.mean(dim=0, keepdim=True); return r * c / v.mean().clamp_min(1e-38)
T00 = time.time()
BASE, GAP, STEPS, EVALS = (40, 20, 30, (0, 5, 15, 30)) if SMOKE else (400, 100, 100, (0, 10, 40, 100))
VARIANTS = ["exact", "e025", "e1", "e4", "e16", "pkg"]; EPSV = {"e025": 0.25, "e1": 1.0, "e4": 4.0, "e16": 16.0, "pkg": 1.0}
for LR in LRS:
    model.load_state_dict(PUBLIC); opt = new_opt(LR); g = torch.Generator().manual_seed(1); t0 = time.time()
    for _ in range(BASE): step(opt, g)
    W0 = copy.deepcopy(model.state_dict()); l0 = val_loss()
    for _ in range(GAP): step(opt, g)
    W1 = copy.deepcopy(model.state_dict()); O1 = copy.deepcopy(opt.state_dict()); l1 = val_loss(); per = (time.time() - t0) / (BASE + GAP)
    SEEDS = [11, 12, 13] if SMOKE else [11, 12]
    print("\n================ learning rate %g ================" % LR)
    print("%.2f s per step; held-out loss %.4f at checkpoint 0 (step %d), %.4f at checkpoint 1 (step %d): these %d steps changed it by %+.4f" % (per, l0, BASE, l1, BASE + GAP, GAP, l1 - l0), flush=True)
    fl = [k for k in W1 if W1[k].dtype == torch.float32]
    d_all = torch.cat([(W1[k].double() - W0[k].double()).reshape(-1) for k in fl]).numpy(); nz = d_all[d_all != 0]
    print("change between the checkpoints, in learning rates: median |change| %.2f, 90%% below %.1f, largest %.0f; %.1f%% of the weights changed by less than 1/8 of a learning rate" % (
        np.median(np.abs(d_all)) / LR, np.quantile(np.abs(d_all), 0.9) / LR, np.abs(d_all).max() / LR, 100 * np.mean(np.abs(d_all) < LR / 8)))
    def make(variant):
        w = copy.deepcopy(W1); o = copy.deepcopy(O1); bits = None
        if variant != "exact":
            q = EPSV[variant] * LR; ent = 0.0; n = 0
            for k in fl:
                kq = torch.round((W1[k].double() - W0[k].double()) / q); w[k] = (W0[k].double() + kq * q).float()
                a = kq.reshape(-1)[::4].numpy().astype(np.int64); _, c = np.unique(a, return_counts=True); p = c / a.size; ent += float(-(p * np.log2(p)).sum()) * W1[k].numel(); n += W1[k].numel()
            bits = ent / n
        if variant == "pkg":
            for st in o["state"].values():
                st["exp_avg"] = torch.zeros_like(st["exp_avg"])
                if st["exp_avg_sq"].dim() == 2: st["exp_avg_sq"] = factored(st["exp_avg_sq"]).clone()
        return w, o, bits
    def branch(variant, seed):
        w, o, bits = make(variant); model.load_state_dict(w); op = new_opt(LR); op.load_state_dict(o); gg = torch.Generator().manual_seed(seed); out = {}
        for s in range(STEPS + 1):
            if s in EVALS: out[s] = val_loss()
            if s < STEPS: step(op, gg)
        return out, bits
    R = {}; BITS = {}
    for seed in SEEDS:
        for v in VARIANTS: R[v, seed], BITS[v] = branch(v, seed)
        print("  data order %d done (%.0f s)" % (seed, time.time() - T00), flush=True)
    per_step = abs(l1 - l0) / GAP
    print("exact resume by data order: " + "; ".join("+%d: %s (spread %.4f)" % (s, " ".join("%.4f" % R["exact", sd][s] for sd in SEEDS), max(R["exact", sd][s] for sd in SEEDS) - min(R["exact", sd][s] for sd in SEEDS)) for s in EVALS[1:]))
    print("one step moved the held-out loss by about %.5f between the two checkpoints" % per_step)
    print("difference to the exact resume, same data order: mean [each data order]; then the size")
    for v in VARIANTS[1:]:
        cells = []
        for s in EVALS:
            d = [R[v, sd][s] - R["exact", sd][s] for sd in SEEDS]; cells.append("+%d: %+.4f [%s]" % (s, float(np.mean(d)), " ".join("%+.4f" % x for x in d)))
        d0 = float(np.mean([R[v, sd][0] - R["exact", sd][0] for sd in SEEDS])); state = 0.0 if v == "pkg" else 64.0
        print("   %-5s %s | at resume = %.1f steps' worth | weights %.2f bits%s -> %.1f%% of the 96 raw bits" % (
            v, "   ".join(cells), d0 / per_step if per_step else float("nan"), BITS[v], "" if v == "pkg" else " (+ optimizer state, not counted)", 100 * (BITS[v] + (0.02 if v == "pkg" else 0)) / 96), flush=True)
print("\ntotal %.0f s" % (time.time() - T00))
