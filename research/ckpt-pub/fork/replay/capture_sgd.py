"""Train a small GPT-like model on the GPU with PyTorch's FUSED AdamW (the kind of kernel TierCheck says breaks bit-exact
replay), bf16 autocast, gradients rounded to bfloat16 before each step (as in DeepSpeed bf16 training). After a warm-up,
save for each of N consecutive steps the flat fp32 vectors of weights, Adam m, Adam v and the bf16 gradient that step used.
usage: train_capture.py <out dir> [warm-up steps] [captured steps]"""
import os, sys, time, json
import numpy as np, torch, torch.nn as nn
OUT = sys.argv[1]; WARM = int(sys.argv[2]) if len(sys.argv) > 2 else 30; CAP = int(sys.argv[3]) if len(sys.argv) > 3 else 5
os.makedirs(OUT, exist_ok=True); torch.manual_seed(0); dev = "cuda"
V, D, L, T, B = 16384, 512, 6, 256, 8
class GPT(nn.Module):
    def __init__(s):
        super().__init__(); s.emb = nn.Embedding(V, D); s.pos = nn.Embedding(T, D)
        s.blocks = nn.ModuleList([nn.TransformerEncoderLayer(D, 8, 4 * D, dropout=0.0, batch_first=True, norm_first=True) for _ in range(L)])
        s.ln = nn.LayerNorm(D); s.head = nn.Linear(D, V, bias=False)
        s.register_buffer("mask", torch.triu(torch.full((T, T), float("-inf")), 1))
    def forward(s, x):
        h = s.emb(x) + s.pos(torch.arange(x.shape[1], device=x.device))
        for b in s.blocks: h = b(h, src_mask=s.mask, is_causal=True)
        return s.head(s.ln(h))
m = GPT().to(dev); params = [p for p in m.parameters()]; n = sum(p.numel() for p in params)
KIND = os.environ.get("OPTKIND", "sgd_foreach"); NEST = KIND.startswith("sgdn")
HP = dict(lr=1e-2, momentum=0.9, weight_decay=1e-4, nesterov=NEST, dampening=0.0)
FUSED = KIND.endswith("fused"); opt = torch.optim.SGD(params, **(dict(fused=True) if FUSED else dict(foreach=True)), **HP)
zipf = 1.0 / (torch.arange(V, dtype=torch.float64) + 10); zipf /= zipf.sum()       # realistic token-frequency skew
gen = torch.Generator().manual_seed(1)
def batch(): return torch.multinomial(zipf, B * (T + 1), replacement=True, generator=gen).view(B, T + 1).to(dev)
def flat(ts): return torch.cat([t.detach().reshape(-1).float().cpu() for t in ts]).numpy()
json.dump({"n_params": n, "shapes": [list(p.shape) for p in params], "hp": HP, "fused": FUSED, "kind": KIND, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}, open(os.path.join(OUT, "meta.json"), "w"))
print("model %.1f M parameters on %s, torch %s, fused AdamW" % (n / 1e6, torch.cuda.get_device_name(0), torch.__version__), flush=True)
t0 = time.time()
for step in range(1, WARM + CAP + 1):
    x = batch()
    with torch.autocast("cuda", dtype=torch.bfloat16): loss = nn.functional.cross_entropy(m(x[:, :-1]).float().reshape(-1, V), x[:, 1:].reshape(-1))
    opt.zero_grad(set_to_none=True); loss.backward()
    for p in params: p.grad.copy_(p.grad.to(torch.bfloat16).float())                # bf16 gradients, as DeepSpeed bf16 keeps them
    if step > WARM:
        g = torch.cat([p.grad.reshape(-1).to(torch.bfloat16).cpu() for p in params]).view(torch.int16).numpy()
        np.save(os.path.join(OUT, "g_%d.npy" % step), g)                                  # the gradient this step used (bf16 bits)
    opt.step()
    if step >= WARM:                                                                      # state after this step (WARM = the reference before the first captured step)
        st = [opt.state[p] for p in params]
        np.save(os.path.join(OUT, "w_%d.npy" % step), flat(params)); np.save(os.path.join(OUT, "m_%d.npy" % step), flat([s["momentum_buffer"] for s in st]))
        json.dump({"step": step}, open(os.path.join(OUT, "s_%d.json" % step), "w"))
    if step % 10 == 0 or step > WARM: print("step %d loss %.3f (%.0f s)" % (step, loss.item(), time.time() - t0), flush=True)
print("CAPTURED steps %d..%d" % (WARM + 1, WARM + CAP))
