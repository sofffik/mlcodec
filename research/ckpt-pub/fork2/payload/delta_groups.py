"""Post-mortem of run g9: a rounding step per weight from the optimizer's second moments (q_i = c / sqrt(v_i)) wrecked
the model at every size, although the damage it predicted in advance matched the error it measured. Suspected cause:
v is tiny for weights the recent training batches did not use (rare token rows, the 'never touched' rows), so q_i is
enormous there; the rare random roundings that hit such a weight move it by a huge amount - and the held-out text
does use those weights. In short: v says how much training touched a weight, not how much the model needs it.
Here, on a chain of 3 checkpoint changes at lr 1e-5 (closed loop, random rounding, 3 seeds):
  1. where does the cliff of the uniform step come from? Everything is rounded at 3e-5 except ONE group of tensors,
     which is rounded at 3e-4 or 1e-3. The group whose coarse rounding costs most is where the sensitivity lives.
  2. the per-weight step again, but kept between a floor and a ceiling: q_i = clip(c / sqrt(v_i), 3e-5, qmax).
  3. how many weights have a tiny v (the suspected cause), by group."""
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
    torch.manual_seed(0); model = _M(); z = np.random.default_rng(0).zipf(1.2, 60000); ids = torch.from_numpy(np.minimum(z - 1, 1999).astype(np.int64)); LR = 1e-3
    QB, QC = 1e-5, [1e-4, 1e-3]
else:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m"); model = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-70m").float()
    text = urllib.request.urlopen("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt", timeout=60).read().decode()
    ids = tok(text, return_tensors="pt").input_ids[0]; LR = 1e-5
    QB, QC = 3e-5, [3e-4, 1e-3]
model.train(); NB, L = 2, 64
cut = int(len(ids) * 0.9); train_ids, val_ids = ids[:cut], ids[cut:]
gv = torch.Generator().manual_seed(99)
val = [torch.stack([val_ids[o:o + L] for o in torch.randint(0, len(val_ids) - L - 1, (8,), generator=gv)]) for _ in range(4 if SMOKE else 16)]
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
def group(k):
    if "embed_in" in k: return "input embedding"
    if "embed_out" in k: return "output embedding"
    if "layernorm" in k or "layer_norm" in k: return "layer norms"
    if k.endswith(".bias"): return "biases"
    if "query_key_value" in k: return "attention in"
    if "attention.dense" in k: return "attention out"
    if "dense_h_to_4h" in k: return "MLP in"
    if "dense_4h_to_h" in k: return "MLP out"
    return "MLP in" if SMOKE and "mlp" in k else "other"
T0 = time.time(); WARM, HOP = (30, 15) if SMOKE else (300, 100)
ps = [p for p in model.parameters() if p.requires_grad]; names = {id(p): n for n, p in model.named_parameters()}
opt = torch.optim.AdamW(ps, lr=LR, betas=(B1, B2), eps=EPS, weight_decay=WD); g = torch.Generator().manual_seed(1)
for _ in range(WARM): step(opt, g)
W = [copy.deepcopy(model.state_dict())]; V = []
for _ in range(3):
    for _ in range(HOP): step(opt, g)
    W.append(copy.deepcopy(model.state_dict())); V.append({names[id(p)]: opt.state[p]["exp_avg_sq"].clone() for p in ps})
keys = list(V[0].keys()); n = sum(W[0][k].numel() for k in keys); lw3 = val_loss(W[3])
groups = sorted({group(k) for k in keys}, key=lambda s: -sum(W[0][k].numel() for k in keys if group(k) == s))
print("learning rate %g, chain of 3 changes of %d steps; held-out loss at the last checkpoint %.4f (%.0f s)" % (LR, HOP, lw3, time.time() - T0))
print("\n3. share of weights whose second moment is tiny (below 1e-18; their step c/sqrt(v) would be huge), by group:")
for gname in groups:
    ks = [k for k in keys if group(k) == gname]; tot = sum(W[0][k].numel() for k in ks)
    tiny = sum(int((factored(V[2][k]) < 1e-18).sum()) for k in ks); tiny_raw = sum(int((V[2][k] < 1e-18).sum()) for k in ks)
    print("   %-17s %5.1f%% of all weights   tiny v: %5.1f%% (row x column form) / %5.1f%% (exact v)" % (gname, 100.0 * tot / n, 100.0 * tiny / tot, 100.0 * tiny_raw / tot))
def chain(qfun, seed):
    gen = torch.Generator().manual_seed(seed); R = copy.deepcopy(W[0]); ent = 0.0
    for h in (1, 2, 3):
        for k in keys:
            q = qfun(h, k); x = (W[h][k].double() - R[k].double()) / q
            kq = torch.floor(x + torch.rand(x.shape, generator=gen, dtype=torch.float64)); R[k] = (R[k].double() + kq * q).float()
            a = kq.reshape(-1)[::4].numpy().astype(np.int64); _, c = np.unique(a, return_counts=True); p = c / a.size; ent += float(-(p * np.log2(p)).sum()) * W[h][k].numel()
    return val_loss(R) - lw3, ent / n / 3
def report(label, qfun):
    res = [chain(qfun, s) for s in (1, 2, 3)]; j = [r[0] for r in res]
    print("   %-44s %5.2f bits/weight/change   jump %+.5f [%s]" % (label, res[0][1], float(np.mean(j)), " ".join("%+.5f" % x for x in j)), flush=True)
print("\n1. everything rounded at %.0e except one group (closed loop, mean over 3 random roundings):" % QB)
report("all at %.0e" % QB, lambda h, k: QB)
for qc in QC: report("all at %.0e" % qc, lambda h, k, qc=qc: qc)
for qc in QC:
    for gname in groups: report("only %s at %.0e" % (gname, qc), lambda h, k, gname=gname, qc=qc: qc if group(k) == gname else QB)
print("\n2. per-weight step, kept between %.0e and a ceiling: q_i = clip(c / sqrt(v_i), %.0e, ceiling), v as row x column values:" % (QB, QB))
for ceil in QC:
    for c in ((1e-6, 1e-5) if SMOKE else (1e-8, 1e-7)):
        report("c=%.0e, ceiling %.0e" % (c, ceil), lambda h, k, c=c, ceil=ceil: (c / torch.sqrt(factored(V[h - 1][k].double()).clamp_min(1e-30))).clamp(QB, ceil))
print("\ntotal %.0f s" % (time.time() - T0))
