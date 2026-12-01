"""Second round of 'how much optimizer state does training need while it runs' (Pythia-70m, AdamW, state cut after
EVERY step). Round one: 4-bit second moments and 8-bit first moments passed, no first moments at all passed, one value
per row for the second moments FAILED (76% of the progress kept). This round:
  D     no first moments + second moments at 4 mantissa bits (random rounding)      13 bits of state per weight (of 64)
  F     no first moments + second moments as a power of two only                     9 bits
  v0s   second moments as a power of two only, first moments kept                   41 bits
  vfac  second moments of every matrix from one value per row and one per column     32 bits (m) + ~0
  E     no first moments + vfac                                                     ~0 bits
and, for the failed variant, the measurement of why: how far the stored second moments are from 'one value per row'
and from 'row value x column value'."""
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
def cut_bits(t, k, gen):                               # keep sign+exponent and k mantissa bits, in place, rounding up or down at random
    sh = 23 - k; bits = t.view(torch.int32)
    bits.add_(torch.randint(0, 1 << sh, bits.shape, generator=gen, dtype=torch.int32)); bits.bitwise_and_(~((1 << sh) - 1))
def factored(v):                                       # row value x column value / overall value, as Adafactor stores second moments
    r = v.mean(dim=1, keepdim=True); c = v.mean(dim=0, keepdim=True); return r * c / v.mean().clamp_min(1e-38)
NOM = {"D", "F", "E"}; KEEP = None
def run(variant, seed, steps, evals):
    global KEEP
    model.load_state_dict(W0)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, betas=(0.0 if variant in NOM else B1, B2), eps=EPS, weight_decay=WD)
    g = torch.Generator().manual_seed(seed); gr = torch.Generator().manual_seed(1000 + seed); out = {}
    for s in range(steps + 1):
        if s in evals: out[s] = val_loss()
        if s == steps: break
        off = torch.randint(0, len(train_ids) - L - 1, (NB,), generator=g); x = torch.stack([train_ids[o:o + L] for o in off])
        model(x, labels=x).loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for st in opt.state.values():
                v = st["exp_avg_sq"]
                if variant == "D": cut_bits(v, 4, gr)
                elif variant in ("F", "v0s"): cut_bits(v, 0, gr)
                elif variant in ("vfac", "E") and v.dim() == 2: v.copy_(factored(v))
    if variant == "exact" and KEEP is None: KEEP = [st["exp_avg_sq"].clone() for st in opt.state.values()]
    return out
VARIANTS = ["exact", "D", "F", "v0s", "vfac", "E"]; BITS = {"exact": 64, "D": 13, "F": 9, "v0s": 41, "vfac": 32, "E": 0}
t0 = time.time(); run("D", 5, 6, ()); per = (time.time() - t0) / 6; t1 = time.time(); val_loss(); tv = time.time() - t1
STEPS = 40 if SMOKE else 250; EVALS = (0, 10, 20, 40) if SMOKE else (0, 50, 125, 250)
SEEDS = [11, 12, 13] if SMOKE or len(VARIANTS) * 3 * (per * STEPS + 4 * tv) < 3600 else [11, 12]
print("%.2f s per step, %.1f s per evaluation; %d variants x %d data orders x %d steps" % (per, tv, len(VARIANTS), len(SEEDS), STEPS), flush=True)
R = {}
for seed in SEEDS:
    for v in VARIANTS: R[v, seed] = run(v, seed, STEPS, EVALS)
    print("  data order %d done (%.0f s)" % (seed, time.time() - t0), flush=True)
print("\nheld-out loss, exact AdamW, by data order:")
for s in EVALS: print("   after %3d steps: %s   spread %.4f" % (s, "  ".join("%.4f" % R["exact", sd][s] for sd in SEEDS), max(R["exact", sd][s] for sd in SEEDS) - min(R["exact", sd][s] for sd in SEEDS)))
gain = float(np.mean([R["exact", sd][EVALS[0]] - R["exact", sd][EVALS[-1]] for sd in SEEDS]))
print("   exact training lowered the held-out loss by %.4f in %d steps" % (gain, STEPS))
print("\ndifference to exact AdamW with the SAME data order: mean [each data order]")
for v in VARIANTS[1:]:
    cells = []
    for s in EVALS[1:]:
        d = [R[v, sd][s] - R["exact", sd][s] for sd in SEEDS]; cells.append("after %3d: %+.4f [%s]" % (s, float(np.mean(d)), " ".join("%+.3f" % x for x in d)))
    kept = float(np.mean([(R[v, sd][EVALS[0]] - R[v, sd][EVALS[-1]]) for sd in SEEDS])) / gain if gain else float("nan")
    print("   %-5s %2d of 64 bits   " % (v, BITS[v]) + "   ".join(cells) + "   progress kept %5.1f%%" % (100 * kept), flush=True)
print("\nwhy 'one value per row' failed: second moments of the exact run after %d steps, matrices only." % STEPS)
print("How far is each stored value from the approximation, as a factor (2.0 = off by a factor of two either way):")
er, ef, wts = [], [], []
for v in KEEP:
    if v.dim() != 2: continue
    nz = v > 0
    if int(nz.sum()) < 1000: continue
    lr_ = torch.log2(v[nz] / v.mean(dim=1, keepdim=True).expand_as(v)[nz].clamp_min(1e-38)).abs(); lf_ = torch.log2(v[nz] / factored(v)[nz].clamp_min(1e-38)).abs()
    er.append(lr_.numpy()); ef.append(lf_.numpy())
er = np.concatenate(er); ef = np.concatenate(ef)
for name, e in (("one value per row", er), ("row value x column value", ef)):
    print("   %-26s median factor %.2f, for a tenth of the values more than %.1f, for one in a hundred more than %.0f" % (name, 2 ** np.median(e), 2 ** np.quantile(e, 0.9), 2 ** np.quantile(e, 0.99)))
print("   (the step size goes with one over the square root of this value, so a factor of 4 here is a step twice too big or too small)")
print("\nmemory while training, float32 everywhere: weights 32 + gradient 32 + optimizer state 64 = 128 bits per weight; D: 77 (-40%), F: 73 (-43%), E: 64 (-50%)")
print("total %.0f s" % (time.time() - t0))
