"""How much optimizer state does training need WHILE it runs? Fine-tune Pythia-70m with AdamW several times from the
same start; in each variant the optimizer's state is cut down after EVERY step, so the variant never has more than
that to work with. Held-out loss is compared with the exact run under the same data order, and with the spread
between exact runs under different data orders.
  vrow  second moments: one value per row of every matrix (the mean)        ~0 bits per weight instead of 32
  v4s   second moments: sign+exponent and 4 mantissa bits, rounded at random up or down   13 bits
  m8    first moments: sign+exponent and 8 mantissa bits                    17 bits
  nom   no first moments at all (beta1 = 0)                                  0 bits
  C     vrow + m8                                                           17 bits of state per weight instead of 64"""
import copy, os, sys, time, urllib.request
import numpy as np, torch
SMOKE = bool(os.environ.get("SMOKE"))
torch.manual_seed(0); torch.set_num_threads(os.cpu_count())
LR, B1, B2, EPS, WD = 1e-5, 0.9, 0.999, 1e-8, 0.01
if SMOKE:
    class _M(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.e = torch.nn.Embedding(2000, 48); s.h = torch.nn.Linear(48, 48); s.l = torch.nn.Linear(48, 2000)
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
def cut_bits(t, k, gen=None):                          # keep sign+exponent and k mantissa bits, in place; gen: round up or down at random
    sh = 23 - k; bits = t.view(torch.int32)
    if gen is None: bits.add_(1 << (sh - 1))
    else: bits.add_(torch.randint(0, 1 << sh, bits.shape, generator=gen, dtype=torch.int32))
    bits.bitwise_and_(~((1 << sh) - 1))
def run(variant, seed, steps, evals):
    model.load_state_dict(W0); beta1 = 0.0 if variant == "nom" else B1
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, betas=(beta1, B2), eps=EPS, weight_decay=WD)
    g = torch.Generator().manual_seed(seed); gr = torch.Generator().manual_seed(1000 + seed); out = {}
    for s in range(steps + 1):
        if s in evals: out[s] = val_loss()
        if s == steps: break
        off = torch.randint(0, len(train_ids) - L - 1, (NB,), generator=g); x = torch.stack([train_ids[o:o + L] for o in off])
        model(x, labels=x).loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for st in opt.state.values():
                v, m = st["exp_avg_sq"], st["exp_avg"]
                if variant in ("vrow", "C") and v.dim() == 2: v.copy_(v.mean(dim=1, keepdim=True).expand_as(v))
                if variant == "v4s": cut_bits(v, 4, gr)
                if variant in ("m8", "C"): cut_bits(m, 8)
    return out
VARIANTS = ["exact", "vrow", "v4s", "m8", "nom", "C"]; BITS = {"exact": 64, "vrow": 32, "v4s": 45, "m8": 49, "nom": 32, "C": 17}
t0 = time.time(); run("C", 5, 6, ()); per = (time.time() - t0) / 6; t1 = time.time(); val_loss(); tv = time.time() - t1
STEPS = 40 if SMOKE else 250; EVALS = (0, 10, 20, 40) if SMOKE else (0, 50, 125, 250)
SEEDS = [11, 12, 13] if SMOKE or len(VARIANTS) * 3 * (per * STEPS + 4 * tv) < 3600 else [11, 12]
print("%.2f s per step with the state cut every step, %.1f s per evaluation; %d variants x %d data orders x %d steps" % (per, tv, len(VARIANTS), len(SEEDS), STEPS), flush=True)
R = {}
for seed in SEEDS:
    for v in VARIANTS: R[v, seed] = run(v, seed, STEPS, EVALS)
    print("  data order %d done (%.0f s)" % (seed, time.time() - t0), flush=True)
print("\nheld-out loss, exact AdamW, by data order (the spread is what 'no difference' is judged against):")
for s in EVALS: print("   after %3d steps: %s   spread %.4f" % (s, "  ".join("%.4f" % R["exact", sd][s] for sd in SEEDS), max(R["exact", sd][s] for sd in SEEDS) - min(R["exact", sd][s] for sd in SEEDS)))
gain = float(np.mean([R["exact", sd][EVALS[0]] - R["exact", sd][EVALS[-1]] for sd in SEEDS]))
print("   exact training lowered the held-out loss by %.4f in %d steps" % (gain, STEPS))
print("\ndifference to exact AdamW with the SAME data order (mean; in brackets the largest single one); last column: share of the exact run's progress that was kept")
print("   %-6s %-14s " % ("", "state bits") + "".join("   after %3d steps    " % s for s in EVALS[1:]))
for v in VARIANTS[1:]:
    cells = []
    for s in EVALS[1:]:
        d = [R[v, sd][s] - R["exact", sd][s] for sd in SEEDS]; cells.append("%+.4f (%+.4f)" % (float(np.mean(d)), max(d, key=abs)))
    kept = float(np.mean([(R[v, sd][EVALS[0]] - R[v, sd][EVALS[-1]]) for sd in SEEDS])) / gain if gain else float("nan")
    print("   %-6s %2d of 64       " % (v, BITS[v]) + "   ".join("%-19s" % c for c in cells) + "   progress kept %5.1f%%" % (100 * kept), flush=True)
print("\nmemory while training, float32 everywhere: weights 32 + gradient 32 + optimizer state 64 = 128 bits per weight; with C: 32 + 32 + 17 = 81 (-37%)")
print("total %.0f s" % (time.time() - t0))
