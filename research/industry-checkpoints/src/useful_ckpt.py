"""Sofi: 'many checkpoints are a step in a wrong direction or improve too little'.
(1) Real 7B model (OLMo-2, one 4096x4096 matrix, steps 246k/247k/248k): how much of the movement between checkpoints is net progress and how much is undone?
(2) Toy run: a checkpoint every 50 steps for 4000 steps, held-out loss measured at each: how many checkpoints are a real improvement?"""
import sys, numpy as np, torch, torch.nn.functional as F
P = "C:/tmp/industry/checkpoints/data/olmo7b/model_layers_10_self_attn_o_proj_weight"
W = [np.fromfile(P + ".%d.f32" % s, "<f4").astype(np.float64) for s in (246000, 247000, 248000)]
d1 = W[1] - W[0]; d2 = W[2] - W[1]; net = W[2] - W[0]; n1, n2, nn = np.linalg.norm(d1), np.linalg.norm(d2), np.linalg.norm(net)
print("(1) 7B matrix: move 246k->247k = %.1f%% of the weight size, 247k->248k = %.1f%%, net 246k->248k = %.1f%%" % (100 * n1 / np.linalg.norm(W[1]), 100 * n2 / np.linalg.norm(W[1]), 100 * nn / np.linalg.norm(W[1])))
print("    direction of the second move against the first: cosine %+.3f; net distance / path length = %.3f (1.0 = straight line, 0.71 = random walk)" % (float(d1 @ d2 / (n1 * n2)), nn / (n1 + n2)))
back = -float(d1 @ d2) / float(d1 @ d1); print("    share of the first move that the second move takes back: %.1f%%" % (100 * back))
sys.path.insert(0, "C:/tmp/industry/checkpoints/src")
import optim_toy_model as M
dev = M.dev; torch.manual_seed(0); m = M.GPT().to(dev); opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1); g = torch.Generator().manual_seed(1); ge = torch.Generator().manual_seed(99)
def batch(gen):
    ix = torch.randint(0, len(M.data) - M.CTX - 1, (M.BS,), generator=gen); return torch.stack([M.data[i:i + M.CTX] for i in ix]).to(dev), torch.stack([M.data[i + 1:i + M.CTX + 1] for i in ix]).to(dev)
EV = [batch(ge) for _ in range(20)]
def evalloss():
    with torch.no_grad(): return float(np.mean([F.cross_entropy(m(x).view(-1, 256), y.view(-1)).item() for x, y in EV]))
L = []
for s in range(1, 4001):
    x, y = batch(g); loss = F.cross_entropy(m(x).view(-1, 256), y.view(-1)); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    if s % 50 == 0: L.append(evalloss())
L = np.array(L); n = len(L); best = np.minimum.accumulate(L); prev_best = np.concatenate([[np.inf], best[:-1]])
worse = L[1:] > L[:-1]; newbest = L < prev_best
print("(2) toy run: %d checkpoints (every 50 steps), held-out loss %.3f -> %.3f" % (n, L[0], L[-1]))
for name, sl in (("whole run", slice(0, n)), ("second half", slice(n // 2, n))):
    k = sl.stop - sl.start; nb = newbest[sl]; gain = (prev_best[sl] - L[sl]) / prev_best[sl]
    print("    %-11s: worse than the checkpoint before it: %2.0f%% | not a new best: %2.0f%% | new best by at least 0.5%%: %2.0f%% | by at least 0.1%%: %2.0f%%"
          % (name, 100 * np.mean(worse[max(sl.start - 1, 0):sl.stop - 1]), 100 * np.mean(~nb), 100 * np.mean(gain >= 0.005), 100 * np.mean(gain >= 0.001)))
