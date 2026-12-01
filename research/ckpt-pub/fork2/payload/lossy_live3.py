"""Third round: other ways to keep the optimizer's second moments small WITHOUT erasing the differences between weights
(one value per row lost a quarter of the progress twice). Pythia-70m, AdamW, state cut after EVERY step.
  pool8 / pool64   one value per 8 / 64 neighbouring weights of a row                          4 / 0.5 bits per weight
  rc2   row value x column value, plus a 2-bit correction per weight (x1/16, x1/4, x1, x4)      2 bits
  rc3   the same with a 3-bit correction in steps of two (x1/16 ... x8)                         3 bits
  G     rc2 and no first moments                                                               2 bits of state per weight (of 64)
First moments are kept in all but G, so each line shows the effect of the second moments alone."""
import copy, os, sys, time, urllib.request
import numpy as np, torch
SMOKE = bool(os.environ.get("SMOKE"))
torch.manual_seed(0); torch.set_num_threads(os.cpu_count())
LR, B1, B2, EPS, WD = 1e-5, 0.9, 0.999, 1e-8, 0.01
if SMOKE:
    class _M(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.e = torch.nn.Embedding(2000, 64); s.h = torch.nn.Linear(64, 64); s.l = torch.nn.Linear(64, 2000)
        def forward(s, x, labels=None):
            o = s.l(torch.tanh(s.h(s.e(x)))); r = type("R", (), {})(); r.loss = torch.nn.functional.cross_entropy(o[:, :-1].reshape(-1, 2000), labels[:, 1:].reshape(-1)); return r
    model = _M(); z = np.random.default_rng(0).zipf(1.2, 60000); ids = torch.from_numpy(np.minimum(z - 1, 1999).astype(np.int64)); LR = 1e-3
else:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m"); model = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-70m").float()
    text = urllib.request.urlopen("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt", timeout=60).read().decode()
    ids = tok(text, return_tensors="pt").input_ids[0]
model.train(); NB, L = 2, 64
cut = int(len(ids) * 0.9); train_ids, val_ids = ids[:cut], ids[cut:]
gv = torch.Generator().manual_seed(99)
val = [torch.stack([val_ids[o:o + L] for o in torch.randint(0, len(val_ids) - L - 1, (8,), generator=gv)]) for _ in range(4 if SMOKE else 12)]
W0 = copy.deepcopy(model.state_dict())
def val_loss():
    model.eval()
    with torch.no_grad(): v = float(np.mean([float(model(x, labels=x).loss) for x in val]))
    model.train(); return v
def factored(v):
    r = v.mean(dim=1, keepdim=True); c = v.mean(dim=0, keepdim=True); return r * c / v.mean().clamp_min(1e-38)
def rc(v, bits, step):                                 # row x column, each weight corrected by 2^(step * e), e a signed number of `bits` bits
    vh = factored(v).clamp_min(1e-38)
    e = torch.round(torch.log2(v.clamp_min(1e-38) / vh) / step).clamp_(-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
    out = vh * torch.pow(2.0, e * step); out[v == 0] = 0; return out
def pool(v, k):
    if v.shape[1] % k: return v
    return v.view(v.shape[0], v.shape[1] // k, k).mean(dim=2, keepdim=True).expand(-1, -1, k).reshape(v.shape)
def run(variant, seed, steps, evals):
    model.load_state_dict(W0)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, betas=(0.0 if variant == "G" else B1, B2), eps=EPS, weight_decay=WD)
    g = torch.Generator().manual_seed(seed); out = {}
    for s in range(steps + 1):
        if s in evals: out[s] = val_loss()
        if s == steps: break
        off = torch.randint(0, len(train_ids) - L - 1, (NB,), generator=g); x = torch.stack([train_ids[o:o + L] for o in off])
        model(x, labels=x).loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for st in opt.state.values():
                v = st["exp_avg_sq"]
                if v.dim() != 2: continue
                if variant == "pool8": v.copy_(pool(v, 8))
                elif variant == "pool64": v.copy_(pool(v, 64))
                elif variant in ("rc2", "G"): v.copy_(rc(v, 2, 2.0))
                elif variant == "rc3": v.copy_(rc(v, 3, 1.0))
    return out
VARIANTS = ["exact", "pool8", "pool64", "rc2", "rc3", "G"]; BITS = {"exact": "64", "pool8": "36", "pool64": "32.5", "rc2": "34", "rc3": "35", "G": "2"}
t0 = time.time(); run("rc3", 5, 6, ()); per = (time.time() - t0) / 6; t1 = time.time(); val_loss(); tv = time.time() - t1
STEPS = 40 if SMOKE else 250; EVALS = (0, 10, 20, 40) if SMOKE else (0, 50, 125, 250)
SEEDS = [11, 12, 13] if SMOKE or len(VARIANTS) * 3 * (per * STEPS + 4 * tv) < 3700 else [11, 12]
print("%.2f s per step, %.1f s per evaluation; %d variants x %d data orders x %d steps" % (per, tv, len(VARIANTS), len(SEEDS), STEPS), flush=True)
R = {}
for seed in SEEDS:
    for v in VARIANTS: R[v, seed] = run(v, seed, STEPS, EVALS)
    print("  data order %d done (%.0f s)" % (seed, time.time() - t0), flush=True)
print("\nheld-out loss, exact AdamW, by data order:")
for s in EVALS: print("   after %3d steps: %s   spread %.4f" % (s, "  ".join("%.4f" % R["exact", sd][s] for sd in SEEDS), max(R["exact", sd][s] for sd in SEEDS) - min(R["exact", sd][s] for sd in SEEDS)))
gain = float(np.mean([R["exact", sd][EVALS[0]] - R["exact", sd][EVALS[-1]] for sd in SEEDS]))
print("   exact training lowered the held-out loss by %.4f in %d steps" % (gain, STEPS))
print("\ndifference to exact AdamW with the SAME data order: mean [each data order]   (one value per row, measured before: +0.050 / +0.074 / +0.082, 76% of the progress kept)")
for v in VARIANTS[1:]:
    cells = []
    for s in EVALS[1:]:
        d = [R[v, sd][s] - R["exact", sd][s] for sd in SEEDS]; cells.append("after %3d: %+.4f [%s]" % (s, float(np.mean(d)), " ".join("%+.3f" % x for x in d)))
    kept = float(np.mean([(R[v, sd][EVALS[0]] - R[v, sd][EVALS[-1]]) for sd in SEEDS])) / gain if gain else float("nan")
    print("   %-6s %4s of 64 bits   " % (v, BITS[v]) + "   ".join(cells) + "   progress kept %5.1f%%" % (100 * kept), flush=True)
print("total %.0f s" % (time.time() - t0))
