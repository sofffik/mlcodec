"""Check 2. Real Adam state. Fine-tune Pythia-70m with AdamW on text for about a thousand steps on this machine, keep
weights, first moments (m) and second moments (v) at four steps, then measure: how each compresses alone, against a
snapshot 1 / 10 / 100 steps earlier, and against a prediction made from the earlier snapshot."""
import sys, time, urllib.request
import numpy as np
import torch
import mlcodec
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.manual_seed(0); torch.set_num_threads(4)
LR, B1, B2, EPS, WD = 1e-5, 0.9, 0.999, 1e-8, 0.01
tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m"); model = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-70m").float(); model.train()
text = urllib.request.urlopen("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt", timeout=60).read().decode()
ids = tok(text, return_tensors="pt").input_ids[0]; print("training text: %d tokens; model: %.0f M parameters" % (len(ids), sum(p.numel() for p in model.parameters()) / 1e6), flush=True)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=LR, betas=(B1, B2), eps=EPS, weight_decay=WD)
g = torch.Generator().manual_seed(1)
def step():
    off = torch.randint(0, len(ids) - 65, (2,), generator=g); x = torch.stack([ids[o:o + 64] for o in off])
    loss = model(x, labels=x).loss; loss.backward(); opt.step(); opt.zero_grad(set_to_none=True); return float(loss)
t0 = time.time()
for _ in range(20): step()
per = (time.time() - t0) / 20; base = 1000 if per * 1100 < 1500 else 500 if per * 600 < 1500 else 200
print("%.2f s per step; snapshots at steps %d, %d, %d, %d" % (per, base, base + 1, base + 10, base + 100), flush=True)
def snap():
    w = np.concatenate([p.detach().numpy().ravel() for p in params]).astype(np.float32)
    m = np.concatenate([opt.state[p]["exp_avg"].numpy().ravel() for p in params]).astype(np.float32)
    v = np.concatenate([opt.state[p]["exp_avg_sq"].numpy().ravel() for p in params]).astype(np.float32)
    return w, m, v
S = {}; n = 20; losses = []
for target in (base, base + 1, base + 10, base + 100):
    while n < target: losses.append(step()); n += 1
    S[target] = snap()
print("trained %d steps in %.0f s; loss %.3f -> %.3f" % (n, time.time() - t0, np.mean(losses[:20]), np.mean(losses[-20:])), flush=True)
def pct(x, ref=None, level=1): return 100.0 * len(mlcodec.compress(x, ref, level=level)) / x.nbytes
T = base + 100; w, m, v = S[T]
print("\nsizes as % of raw (compact profile). A checkpoint holds weights + m + v: the two moment arrays are two thirds of it.")
print("%-22s %8s %14s %14s %14s" % ("", "alone", "vs 1 step ago", "vs 10 ago", "vs 100 ago"))
rows = {}
for name, idx in (("weights", 0), ("first moments m", 1), ("second moments v", 2)):
    cur1 = S[base + 1][idx]; cur10 = S[base + 10][idx]; cur100 = S[T][idx]; b = S[base][idx]
    rows[name] = (pct(cur100), pct(cur1, b), pct(cur10, b), pct(cur100, b)); print("%-22s %7.2f%% %13.2f%% %13.2f%% %13.2f%%" % ((name,) + rows[name]), flush=True)
print("second moments: smallest value %.3g, share of exact zeros %.4f%% (never negative -> the sign bit carries nothing: 1 bit of 32 = 3.1%%)" % (float(v.min()), 100 * float(np.mean(v == 0))))
print("\nagainst a prediction from the earlier snapshot instead of the earlier snapshot itself:")
b_w, b_m, b_v = S[base]
for K in (1, 10, 100):
    cw, cm, cv = S[base + K]
    pv = (b_v.astype(np.float64) * B2 ** K).astype(np.float32)                                   # v decays by beta2 per step, plus something positive
    pm = (b_m.astype(np.float64) * B1 ** K).astype(np.float32)                                   # m decays by beta1 per step
    t = base + 1; mh = B1 * b_m.astype(np.float64) / (1 - B1 ** t); vh = B2 * b_v.astype(np.float64) / (1 - B2 ** t)
    geo = (1 - B1 ** K) / (1 - B1)                                                               # the momentum already in m keeps pushing for about 10 steps
    pw = (b_w.astype(np.float64) * (1 - LR * WD) ** K - LR * geo * mh / (np.sqrt(vh) + EPS)).astype(np.float32)
    print("  %3d step(s) apart:  weights %6.2f%% (plain delta %6.2f%%)   m %6.2f%% (plain %6.2f%%)   v %6.2f%% (plain %6.2f%%)" % (
        K, pct(cw, pw), pct(cw, b_w), pct(cm, pm), pct(cm, b_m), pct(cv, pv), pct(cv, b_v)), flush=True)
print("\nwhole checkpoint (weights + m + v), % of raw:")
al = (rows["weights"][0] + rows["first moments m"][0] + rows["second moments v"][0]) / 3
print("  each array alone: %.2f%%" % al)
for j, K in ((1, 1), (2, 10), (3, 100)):
    print("  against the checkpoint %3d step(s) earlier: %.2f%%" % (K, (rows["weights"][j] + rows["first moments m"][j] + rows["second moments v"][j]) / 3))
try:
    from zipnn import ZipNN
    z = ZipNN(bytearray_dtype="float32", threads=4)
    print("  ZipNN, each array alone: weights %.2f%%  m %.2f%%  v %.2f%%" % tuple(100.0 * len(z.compress(bytearray(a.tobytes()))) / a.nbytes for a in (w, m, v)))
except Exception as e: print("  ZipNN not run: %r" % (repr(e)[:80],))
