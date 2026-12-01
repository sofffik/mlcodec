"""Post-mortem of run g5: the rule 'round the change to a fixed number of learning rates' did not cost the same at two
learning rates (1/16 of nothing at lr 1e-5, ruinous at lr 1e-4). My explanation, to be tested here: the damage of
rounding is about half of (error x curvature x error), i.e. it grows with the SQUARE of the absolute rounding step q,
whatever the learning rate. Then q must be set in absolute terms, and the loss jump right after rounding must grow
about 4x when q doubles.
Also tests what a real chain of checkpoints needs: each change is rounded against the RECONSTRUCTED previous one
(closed loop, as in video coding), so errors cannot pile up over the chain.
Two learning rates that train stably (1e-5, 3e-5). Checkpoints every 100 steps, a chain of 3 changes."""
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
    torch.manual_seed(0); model = _M(); z = np.random.default_rng(0).zipf(1.2, 60000); ids = torch.from_numpy(np.minimum(z - 1, 1999).astype(np.int64)); LRS = [1e-3, 3e-3]
    QS = [1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
else:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m"); model = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-70m").float()
    text = urllib.request.urlopen("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt", timeout=60).read().decode()
    ids = tok(text, return_tensors="pt").input_ids[0]; LRS = [1e-5, 3e-5]
    QS = [1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4]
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
T0 = time.time(); WARM, HOP = (30, 15) if SMOKE else (300, 100)
for LR in LRS:
    model.load_state_dict(PUBLIC); opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, betas=(B1, B2), eps=EPS, weight_decay=WD)
    g = torch.Generator().manual_seed(1)
    for _ in range(WARM): step(opt, g)
    W = [copy.deepcopy(model.state_dict())]
    for _ in range(3):
        for _ in range(HOP): step(opt, g)
        W.append(copy.deepcopy(model.state_dict()))
    fl = [k for k in W[0] if W[0][k].dtype == torch.float32]
    lw = [val_loss(w) for w in W]
    print("\n================ learning rate %g (%.0f s) ================" % (LR, time.time() - T0))
    print("held-out loss at the four checkpoints (every %d steps): %s; one step moved it by about %.5f" % (HOP, "  ".join("%.4f" % x for x in lw), abs(lw[-1] - lw[0]) / (3 * HOP)))
    med = float(np.median(np.concatenate([(W[1][k] - W[0][k]).abs().reshape(-1).numpy() for k in fl])))
    print("median change of a weight over %d steps: %.2e (= %.1f learning rates)" % (HOP, med, med / LR))
    print("   q (absolute)  q in lr   loss jump at the end of the chain   jump / q^2     bits per weight per change (entropy)   share of raw 32 bits")
    prev = None
    for q in QS:
        R = copy.deepcopy(W[0]); bits = []
        for h in (1, 2, 3):                            # closed loop: round the change against the reconstruction
            ent = 0.0; n = 0
            for k in fl:
                kq = torch.round((W[h][k].double() - R[k].double()) / q); R[k] = (R[k].double() + kq * q).float()
                a = kq.reshape(-1)[::4].numpy().astype(np.int64); _, c = np.unique(a, return_counts=True); p = c / a.size; ent += float(-(p * np.log2(p)).sum()) * W[h][k].numel(); n += W[h][k].numel()
            bits.append(ent / n)
        err = float(np.sqrt(np.mean(np.concatenate([((R[k].double() - W[3][k].double()) ** 2).reshape(-1).numpy() for k in fl]))))
        jump = val_loss(R) - lw[3]
        print("   %9.1e  %8.3f   %+.6f  (rms error %.1e = %.2f q)   %10.3g    %s   %.1f%%" % (q, q / LR, jump, err, err / q, jump / q ** 2, " ".join("%.2f" % b for b in bits), 100 * np.mean(bits) / 32), flush=True)
print("\ntotal %.0f s" % (time.time() - T0))
