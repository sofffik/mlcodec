import copy, sys
import numpy as np, torch
sys.path.insert(0, "C:/tmp/mlcodec-pkg")
from mlcodec import torch_ckpt as tc
torch.manual_seed(0); V, D = 20000, 64
emb = torch.nn.Embedding(V, D); lin = torch.nn.Linear(D, 256)
opt = torch.optim.Adamax(list(emb.parameters()) + list(lin.parameters()), lr=1e-3); g = torch.Generator().manual_seed(1)
def steps(k):
    for _ in range(k):
        ids = torch.randint(0, V // 2, (256,), generator=g); lin(emb(ids)).pow(2).mean().backward(); opt.step(); opt.zero_grad()
steps(300); old = opt.state[emb.weight]["exp_inf"].numpy().copy(); steps(10); new = opt.state[emb.weight]["exp_inf"].numpy().copy()
print("values: zero in old %.1f%%, zero in new %.1f%%, unchanged %.1f%%" % (100 * np.mean(old == 0), 100 * np.mean(new == 0), 100 * np.mean(old.view(np.uint32) == new.view(np.uint32))))
nz = old != 0; q = new[nz].astype(np.float64) / old[nz]; print("ratio of non-zero values: min %.6g median %.6g max %.6g" % (q.min(), np.median(q), q.max()))
print("smallest non-zero old values:", np.sort(old[nz].ravel())[:3], " eps of Adamax = 1e-8")
c = tc._find_rule(new, old, 10); print("candidates from the data:", c)
if c:
    print("chosen:", tc._choose_pred(new, old, c))
    for cand in c:
        p = tc._predict(old, cand); print("  %s: exact %.2f%% of non-zero values" % (cand["kind"], 100 * np.mean(p[nz].view(np.uint32) == new[nz].view(np.uint32))))
# the unchanged half: what does a prediction do to it?
z = ~nz; print("old == 0 half: new values there: distinct", np.unique(new[z])[:5])
