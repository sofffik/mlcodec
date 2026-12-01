"""Which parts of a training checkpoint does further training actually need?
Fine-tune Pythia-70m with AdamW, stop, and continue from that point several times: once from the exact state, and from
states with parts removed or coarsened. A change that training does not need must leave the held-out loss inside the
spread that an exact resume shows by itself when only the order of the data changes.
  m0    first moments dropped (zeros)
  v4    second moments kept to 4 mantissa bits        v0  to the power of two only
  vrow  second moments of every matrix replaced by one value per row (its mean)
  w16 / w12   weights kept to 16 / 12 mantissa bits (float32 has 23)
  A = m0 + v4 + w16      B = m0 + vrow + w12
Size: bits a coder would need per stored value = entropy of sign and exponent + the kept mantissa bits (an estimate,
not our codec's output: it has no mode for shortened mantissas yet)."""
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
    model = _M(); z = np.random.default_rng(0).zipf(1.2, 60000); ids = torch.from_numpy(np.minimum(z - 1, 1999).astype(np.int64))
else:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m"); model = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-70m").float()
    text = urllib.request.urlopen("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt", timeout=60).read().decode()
    ids = tok(text, return_tensors="pt").input_ids[0]
model.train(); NB, L = 2, 64
cut = int(len(ids) * 0.9); train_ids, val_ids = ids[:cut], ids[cut:]
gv = torch.Generator().manual_seed(99)
val = [torch.stack([val_ids[o:o + L] for o in torch.randint(0, len(val_ids) - L - 1, (8,), generator=gv)]) for _ in range(4 if SMOKE else 12)]
def new_opt(): return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, betas=(B1, B2), eps=EPS, weight_decay=WD)
def step(opt, g):
    off = torch.randint(0, len(train_ids) - L - 1, (NB,), generator=g); x = torch.stack([train_ids[o:o + L] for o in off])
    loss = model(x, labels=x).loss; loss.backward(); opt.step(); opt.zero_grad(set_to_none=True); return float(loss)
def val_loss():
    model.eval()
    with torch.no_grad(): v = float(np.mean([float(model(x, labels=x).loss) for x in val]))
    model.train(); return v
opt = new_opt(); g = torch.Generator().manual_seed(1); t0 = time.time()
for _ in range(10): step(opt, g)
per = (time.time() - t0) / 10
BASE = 60 if SMOKE else (1000 if per < 0.7 else 500)
STEPS, EVALS = (30, (0, 5, 15, 30)) if SMOKE else (120, (0, 10, 40, 120))
t1 = time.time(); val_loss(); tv = time.time() - t1
VARIANTS = ["exact", "m0", "v4", "v0", "vrow", "w16", "w12", "A", "B"]
budget = 3000.0 - per * BASE
SEEDS = [11, 12, 13] if SMOKE or len(VARIANTS) * 3 * (per * STEPS + tv * len(EVALS)) < budget else [11, 12]
print("%.2f s per step, %.1f s per evaluation; training %d steps, then %d variants x %d data orders x %d steps" % (per, tv, BASE, len(VARIANTS), len(SEEDS), STEPS), flush=True)
for _ in range(BASE - 10): step(opt, g)
W0 = copy.deepcopy(model.state_dict()); O0 = copy.deepcopy(opt.state_dict()); base_val = val_loss()
print("checkpoint at step %d: held-out loss %.4f (trained %.0f s)" % (BASE, base_val, time.time() - t0), flush=True)

def keep_bits(t, k):                                   # round a float32 tensor to k mantissa bits (zeros stay zeros)
    u = t.numpy().view(np.uint32).astype(np.uint64); sh = 23 - k
    if sh > 0: u = ((u + (1 << (sh - 1))) >> sh) << sh
    return torch.from_numpy(u.astype(np.uint32).view(np.float32).reshape(t.shape).copy())
def make(variant):
    w = copy.deepcopy(W0); o = copy.deepcopy(O0); parts = {"A": ("m0", "v4", "w16"), "B": ("m0", "vrow", "w12")}.get(variant, (variant,))
    for p in parts:
        if p in ("w16", "w12"):
            for k in w:
                if w[k].dtype == torch.float32: w[k] = keep_bits(w[k], int(p[1:]))
        for st in o["state"].values():
            if p == "m0": st["exp_avg"] = torch.zeros_like(st["exp_avg"])
            elif p == "v4": st["exp_avg_sq"] = keep_bits(st["exp_avg_sq"], 4)
            elif p == "v0": st["exp_avg_sq"] = keep_bits(st["exp_avg_sq"], 0)
            elif p == "vrow" and st["exp_avg_sq"].dim() == 2: st["exp_avg_sq"] = st["exp_avg_sq"].mean(dim=1, keepdim=True).expand_as(st["exp_avg_sq"]).clone()
    return w, o
def branch(variant, seed):
    w, o = make(variant); model.load_state_dict(w); opt = new_opt(); opt.load_state_dict(o); g = torch.Generator().manual_seed(seed); out = {}
    for s in range(STEPS + 1):
        if s in EVALS: out[s] = val_loss()
        if s < STEPS: step(opt, g)
    return out
R = {}
for seed in SEEDS:
    for v in VARIANTS:
        R[v, seed] = branch(v, seed)
    print("  data order %d done (%.0f s)" % (seed, time.time() - t0), flush=True)
again = branch("exact", SEEDS[0]); rep = max(abs(again[s] - R["exact", SEEDS[0]][s]) for s in EVALS)
print("\nrepeatability: the same exact resume run twice differs by at most %.2e in held-out loss" % rep)
print("\nheld-out loss after resuming, exact state, by data order (this spread is what 'no difference' has to be judged against):")
for s in EVALS: print("   +%3d steps: %s   spread (max - min) %.4f" % (s, "  ".join("%.4f" % R["exact", sd][s] for sd in SEEDS), max(R["exact", sd][s] for sd in SEEDS) - min(R["exact", sd][s] for sd in SEEDS)))
spread = {s: max(R["exact", sd][s] for sd in SEEDS) - min(R["exact", sd][s] for sd in SEEDS) for s in EVALS}
print("\ndifference to the exact resume with the SAME data order (mean over data orders; in brackets the largest single one):")
print("   %-6s " % "" + "".join("      +%3d steps       " % s for s in EVALS))
for v in VARIANTS[1:]:
    cells = []
    for s in EVALS:
        d = [R[v, sd][s] - R["exact", sd][s] for sd in SEEDS]; cells.append("%+.4f (%+.4f)" % (float(np.mean(d)), max(d, key=abs)))
    print("   %-6s " % v + "   ".join("%-19s" % c for c in cells), flush=True)
print("   for scale: one optimizer step changes the held-out loss by about %.4f; spread between data orders at +%d steps: %.4f" % (
    abs(R["exact", SEEDS[0]][EVALS[1]] - R["exact", SEEDS[0]][EVALS[0]]) / max(1, EVALS[1]), EVALS[-1], spread[EVALS[-1]]))

print("\nsize estimate, bits per value of the whole checkpoint (weights + m + v = 96 bits raw per parameter):")
def ent_bits(a, k):                                    # entropy of sign+exponent (9 bits) plus k mantissa bits; exact zeros cost the entropy only
    u = a.reshape(-1).view(np.uint32); top = (u >> 23).astype(np.int64); c = np.bincount(top, minlength=512); p = c[c > 0] / top.size
    return float(-(p * np.log2(p)).sum()) + k * float(np.mean(u != 0))
wv = np.concatenate([W0[k].numpy().ravel() for k in W0 if W0[k].dtype == torch.float32]); n = wv.size
mv = np.concatenate([st["exp_avg"].numpy().ravel() for st in O0["state"].values()]); vv = np.concatenate([st["exp_avg_sq"].numpy().ravel() for st in O0["state"].values()])
rows = sum(st["exp_avg_sq"].shape[0] if st["exp_avg_sq"].dim() == 2 else st["exp_avg_sq"].numel() for st in O0["state"].values())
bw = {23: ent_bits(wv, 23), 16: ent_bits(wv, 16), 12: ent_bits(wv, 12)}; bm = ent_bits(mv, 23); bv = {23: ent_bits(vv, 23), 4: ent_bits(vv, 4), 0: ent_bits(vv, 0)}
vrow_bits = ent_bits(vv, 23) * rows / vv.size
table = {"exact": (bw[23], bm, bv[23]), "m0": (bw[23], 0, bv[23]), "v4": (bw[23], bm, bv[4]), "v0": (bw[23], bm, bv[0]), "vrow": (bw[23], bm, vrow_bits),
         "w16": (bw[16], bm, bv[23]), "w12": (bw[12], bm, bv[23]), "A": (bw[16], 0, bv[4]), "B": (bw[12], 0, vrow_bits)}
for v in VARIANTS:
    a, b, c = table[v]; print("   %-6s weights %5.1f + m %5.1f + v %5.1f = %5.1f bits  -> %5.1f%% of raw" % (v, a, b, c, a + b + c, 100 * (a + b + c) / 96))
print("\nfrom the optimizer's formulas alone: share of a stored first moment still acting after k steps = %.1f^k -> 10 steps %.0f%%, 30 steps %.0f%%, 50 steps %.1f%%;" % (B1, 100 * B1 ** 10, 100 * B1 ** 30, 100 * B1 ** 50))
print("of a stored second moment = %.3f^k -> 100 steps %.0f%%, 1000 steps %.0f%%, 3000 steps %.0f%%" % (B2, 100 * B2 ** 100, 100 * B2 ** 1000, 100 * B2 ** 3000))
print("total %.0f s" % (time.time() - t0))
