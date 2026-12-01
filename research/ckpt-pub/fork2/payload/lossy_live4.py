"""Fourth round: can the WEIGHTS themselves live in 16 bits while training? Pythia-70m, AdamW, weights rounded after
EVERY step, so training never has more precision than the format gives.
  bf16s   ordinary 16-bit floats (bfloat16: 7 mantissa bits), rounded up or down at random
  row16   16 bits per weight with ONE exponent per row of a matrix (so 15 bits of precision + sign), random rounding
  row12 / row8   the same with 12 / 8 bits per weight, to find where it breaks
  T16     row16 + no first moments + second moments from row x column values:
          16 bits per weight in total, instead of 32 (weights) + 64 (optimizer state)"""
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
def cut_bits(t, k, gen):                               # ordinary float with k mantissa bits, random rounding, in place
    sh = 23 - k; bits = t.view(torch.int32)
    bits.add_(torch.randint(0, 1 << sh, bits.shape, generator=gen, dtype=torch.int32)); bits.bitwise_and_(~((1 << sh) - 1))
def row_fixed(p, bits, gen):                           # one exponent per row (per tensor for vectors), `bits` bits per weight incl. sign, random rounding
    mx = p.abs().amax(dim=1, keepdim=True) if p.dim() == 2 else p.abs().max()
    q = torch.pow(2.0, torch.ceil(torch.log2(mx.clamp_min(1e-30))) - (bits - 1)); r = p / q; fl = torch.floor(r)
    fl.add_((torch.rand(r.shape, generator=gen) < (r - fl)).to(r.dtype)).clamp_(-(2 ** (bits - 1)) + 1, 2 ** (bits - 1) - 1); p.copy_(fl * q)
QUANT = {}                                             # typical rounding step of row16 in learning rates, filled once
def run(variant, seed, steps, evals):
    model.load_state_dict(W0); ps = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(ps, lr=LR, betas=(0.0 if variant == "T16" else B1, B2), eps=EPS, weight_decay=WD)
    g = torch.Generator().manual_seed(seed); gr = torch.Generator().manual_seed(1000 + seed); out = {}
    for s in range(steps + 1):
        if s in evals: out[s] = val_loss()
        if s == steps: break
        off = torch.randint(0, len(train_ids) - L - 1, (NB,), generator=g); x = torch.stack([train_ids[o:o + L] for o in off])
        model(x, labels=x).loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            if variant == "bf16s":
                for p in ps: cut_bits(p.data, 7, gr)
            elif variant in ("row16", "row12", "row8", "T16"):
                b = {"row16": 16, "row12": 12, "row8": 8, "T16": 16}[variant]
                for p in ps: row_fixed(p.data, b, gr)
            if variant == "T16":
                for st in opt.state.values():
                    if st["exp_avg_sq"].dim() == 2: st["exp_avg_sq"].copy_(factored(st["exp_avg_sq"]))
    return out
with torch.no_grad():                                  # how big is one rounding step of row16, in learning rates?
    qs = []
    for p in model.parameters():
        if p.dim() == 2:
            q = torch.pow(2.0, torch.ceil(torch.log2(p.abs().amax(dim=1).clamp_min(1e-30))) - 15); qs.append((q / LR).numpy().repeat(1))
    qs = np.concatenate(qs)
print("row16: one rounding step is %.2f learning rates for the median row (a tenth of the rows above %.2f); row12: %.0f; row8: %.0f" % (np.median(qs), np.quantile(qs, 0.9), 16 * np.median(qs), 256 * np.median(qs)))
VARIANTS = ["exact", "bf16s", "row16", "row12", "row8", "T16"]; BITS = {"exact": "32+64", "bf16s": "16+64", "row16": "16+64", "row12": "12+64", "row8": "8+64", "T16": "16+0"}
t0 = time.time(); run("T16", 5, 6, ()); per = (time.time() - t0) / 6; t1 = time.time(); val_loss(); tv = time.time() - t1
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
print("\ndifference to exact AdamW with the SAME data order: mean [each data order]   (bits per weight: weights + optimizer state)")
for v in VARIANTS[1:]:
    cells = []
    for s in EVALS:
        d = [R[v, sd][s] - R["exact", sd][s] for sd in SEEDS]; cells.append("after %3d: %+.4f [%s]" % (s, float(np.mean(d)), " ".join("%+.3f" % x for x in d)))
    kept = float(np.mean([(R[v, sd][EVALS[0]] - R[v, sd][EVALS[-1]]) for sd in SEEDS])) / gain if gain else float("nan")
    print("   %-6s %6s   " % (v, BITS[v]) + "   ".join(cells) + "   progress kept %5.1f%%" % (100 * kept), flush=True)
print("total %.0f s" % (time.time() - t0))
