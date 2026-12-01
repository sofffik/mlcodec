"""Post-mortem of run g4: 'row x column plus a small per-weight correction' blew up (loss NaN), although row x column
alone trains like exact Adam. Suspected cause: the correction was clipped at the top (x4 or x8) and the row and column
values were recomputed from the clipped result on every step, so the largest second moments were cut again and again
and the whole scale slid down until the step size exploded.
Part 1 measures that: total of the second moments under the old rc3, relative to exact training, step by step.
Part 2 tests the repair: after the correction, the row sums and column sums are put back to the true ones (they are
stored anyway), so clipping can no longer move the scale.   rc3p / rc2p: 3- / 2-bit correction, repaired.
Gp: rc2p and no first moments (2 bits of optimizer state per weight)."""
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
def rc(v, bits, step, repair):
    vh = factored(v).clamp_min(1e-38)
    e = torch.round(torch.log2(v.clamp_min(1e-38) / vh) / step).clamp_(-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
    out = vh * torch.pow(2.0, e * step); out[v == 0] = 0
    if repair:                                         # put back the true row sums, then the true column sums
        out *= v.sum(dim=1, keepdim=True) / out.sum(dim=1, keepdim=True).clamp_min(1e-38)
        out *= v.sum(dim=0, keepdim=True) / out.sum(dim=0, keepdim=True).clamp_min(1e-38)
    return out
MARKS = (2, 5, 10, 20, 40) if SMOKE else (5, 10, 25, 50, 100)
def run(variant, seed, steps, evals, log=None):
    model.load_state_dict(W0)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, betas=(0.0 if variant == "Gp" else B1, B2), eps=EPS, weight_decay=WD)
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
                if variant == "rc3": v.copy_(rc(v, 3, 1.0, False))
                elif variant == "rc3p": v.copy_(rc(v, 3, 1.0, True))
                elif variant in ("rc2p", "Gp"): v.copy_(rc(v, 2, 2.0, True))
            if log is not None and (s + 1) in MARKS:
                log[s + 1] = [float(st["exp_avg_sq"].double().sum()) for st in opt.state.values() if st["exp_avg_sq"].dim() == 2]
    return out
STEPS = 40 if SMOKE else 250; EVALS = (0, 10, 20, 40) if SMOKE else (0, 50, 125, 250)
t0 = time.time(); SEEDS = [11, 12]
la, lb = {}, {}
R = {("exact", 11): run("exact", 11, STEPS, EVALS, la)}
run("rc3", 11, MARKS[-1], (), lb)
print("part 1: total of the second moments under the old rc3, as a share of exact training (same data), and the worst single matrix:")
for s in MARKS:
    a, b = np.array(la[s]), np.array(lb[s]); print("   after %3d steps: all matrices %7.3f%%, worst matrix %9.5f%%" % (s, 100 * b.sum() / a.sum(), 100 * float(np.min(b / np.maximum(a, 1e-300)))), flush=True)
VARIANTS = ["exact", "rc3p", "rc2p", "Gp"]; BITS = {"rc3p": "35", "rc2p": "34", "Gp": "2"}
for seed in SEEDS:
    for v in VARIANTS:
        if (v, seed) not in R: R[v, seed] = run(v, seed, STEPS, EVALS)
    print("  data order %d done (%.0f s)" % (seed, time.time() - t0), flush=True)
print("\npart 2: held-out loss, exact AdamW, by data order:")
for s in EVALS: print("   after %3d steps: %s" % (s, "  ".join("%.4f" % R["exact", sd][s] for sd in SEEDS)))
gain = float(np.mean([R["exact", sd][EVALS[0]] - R["exact", sd][EVALS[-1]] for sd in SEEDS]))
print("   exact training lowered the held-out loss by %.4f in %d steps" % (gain, STEPS))
print("difference to exact AdamW with the SAME data order: mean [each data order]   (row x column alone, measured before: -0.005 / -0.002 / -0.002, 100.6%)")
for v in VARIANTS[1:]:
    cells = []
    for s in EVALS[1:]:
        d = [R[v, sd][s] - R["exact", sd][s] for sd in SEEDS]; cells.append("after %3d: %+.4f [%s]" % (s, float(np.mean(d)), " ".join("%+.3f" % x for x in d)))
    kept = float(np.mean([(R[v, sd][EVALS[0]] - R[v, sd][EVALS[-1]]) for sd in SEEDS])) / gain if gain else float("nan")
    print("   %-5s %3s of 64 bits   " % (v, BITS[v]) + "   ".join(cells) + "   progress kept %5.1f%%" % (100 * kept), flush=True)
print("total %.0f s" % (time.time() - t0))
