"""Real AdamW training of a bigger model on real text: what share of the optimizer's second moments is, K steps later,
bit for bit the stored value multiplied K times by beta2 (so it needs no update and no new storage)?
usage: untouched_big.py <model> <sequences per batch> <tokens per sequence> <warm-up steps> <K list> <seconds allowed>"""
import os, sys, time
import numpy as np, torch
from transformers import AutoModelForCausalLM
name, NB, L, warm = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); Ks = [int(x) for x in sys.argv[5].split(",")]; allowed = float(sys.argv[6])
torch.manual_seed(0); torch.set_num_threads(os.cpu_count())
LR, B1, B2, EPS, WD = 1e-5, 0.9, 0.999, 1e-8, 0.01
ids = torch.from_numpy(np.load("train_ids_pythia.npy").astype(np.int64))
model = AutoModelForCausalLM.from_pretrained(name).float(); model.train()
names = [n for n, p in model.named_parameters() if p.requires_grad]; params = [p for p in model.parameters() if p.requires_grad]
total = sum(p.numel() for p in params); rows = model.get_input_embeddings().weight.shape[0]
tied = model.get_input_embeddings().weight is model.get_output_embeddings().weight
opt = torch.optim.AdamW(params, lr=LR, betas=(B1, B2), eps=EPS, weight_decay=WD)
g = torch.Generator().manual_seed(1); used = []
def step():
    off = torch.randint(0, len(ids) - L - 1, (NB,), generator=g); x = torch.stack([ids[o:o + L] for o in off])
    loss = model(x, labels=x).loss; loss.backward(); opt.step(); opt.zero_grad(set_to_none=True); used.append(np.unique(x[:, :-1].numpy())); return float(loss)
def group(n): return "input embedding" if "embed_in" in n else "output embedding" if "embed_out" in n else "other tensors"
sizes = {}
for n, p in zip(names, params): sizes[group(n)] = sizes.get(group(n), 0) + p.numel()
print("\n==== %s: %.0f M parameters (%s); batch %d x %d = %d tokens; input and output embeddings tied: %s" % (
    name, total / 1e6, ", ".join("%s %.1f%%" % (k, 100.0 * s / total) for k, s in sizes.items()), NB, L, NB * L, tied), flush=True)
t0 = time.time(); step(); step(); per = (time.time() - t0) / 2
while len(Ks) > 1 and per * (warm + Ks[-1]) > allowed: Ks = Ks[:-1]
while warm > 12 and per * (warm + Ks[-1]) > allowed: warm -= 4
print("%.1f s per step; %d warm-up steps, then snapshots after %s more steps" % (per, warm, Ks), flush=True)
for _ in range(warm - 2): step()
def snap():                                            # every value of the embeddings, every 16th of the other tensors
    return [opt.state[p]["exp_avg_sq"].reshape(-1)[::(1 if group(n) != "other tensors" else 16)].clone().numpy() for n, p in zip(names, params)]
base = snap(); mark = len(used); done = 0
for K in Ks:
    for _ in range(K - done): step()
    done = K; cur = snap(); cnt = {k: [0, 0, 0] for k in sizes}
    for n, old, new in zip(names, base, cur):
        o = old.copy(); c = np.float32(B2)
        for _ in range(K): o *= c
        same = o.view(np.uint32) == new.view(np.uint32); w = 1 if group(n) != "other tensors" else 16; a = cnt[group(n)]
        a[0] += w * int(same.sum()); a[1] += w * int((same & (new.view(np.uint32) == 0)).sum()); a[2] += w * same.size
    seen = np.unique(np.concatenate(used[mark:mark + K])).size
    allu = sum(a[0] for a in cnt.values()); alln = sum(a[2] for a in cnt.values())
    print("   over %3d step(s): untouched %5.1f%% of the whole state | " % (K, 100.0 * allu / alln) +
          "   ".join("%s %.2f%% (never touched at all %.1f%%)" % (k, 100.0 * a[0] / a[2], 100.0 * a[1] / a[2]) for k, a in cnt.items()) +
          " | tokens seen in these steps: %d of %d rows -> %.2f%% of rows not in any batch" % (seen, rows, 100.0 * (1 - seen / rows)), flush=True)
print("   total %.0f s" % (time.time() - t0))
