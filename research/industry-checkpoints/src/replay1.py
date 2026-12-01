"""Sofi's motion-vector idea in its exact form: the optimizer state IS the motion vector.
AdamW: w_t = w_(t-1)*(1 - lr*wd) - step_size * m_t / (sqrt(v_t)/sqrt(bc2) + eps), where m_t, v_t are stored in checkpoint t itself.
And m_t, v_t follow exactly from m_(t-1), v_(t-1) and the gradient g_t. So checkpoint t = f(checkpoint t-1, g_t).
OWN TOY RUN (same small transformer as optim_toy.py). Test: replay steps with float32 arithmetic and count weights that
differ in any bit; code what is left. Chains of 1, 10 and 100 steps given only the gradients."""
import sys, math, json, numpy as np, torch
sys.path.insert(0, "C:/tmp/industry/checkpoints/src")
import optim_toy_model as M, bench
dev = M.dev; LR, B1, B2, EPS, WD = 3e-4, 0.9, 0.95, 1e-8, 0.1
torch.manual_seed(0); np.random.seed(0); m = M.GPT().to(dev); params = list(m.parameters())
opt = torch.optim.AdamW(params, lr=LR, betas=(B1, B2), eps=EPS, weight_decay=WD); g = torch.Generator().manual_seed(1)
snap = {}; grads = {}
def state():
    s = opt.state_dict()["state"]
    return [p.detach().clone() for p in params], [s[i]["exp_avg"].clone() for i in range(len(params))], [s[i]["exp_avg_sq"].clone() for i in range(len(params))]
for step in range(1, 2101):
    ix = torch.randint(0, len(M.data) - M.CTX - 1, (M.BS,), generator=g)
    x = torch.stack([M.data[i:i + M.CTX] for i in ix]).to(dev); y = torch.stack([M.data[i + 1:i + M.CTX + 1] for i in ix]).to(dev)
    loss = torch.nn.functional.cross_entropy(m(x).view(-1, 256), y.view(-1)); opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    if step > 2000: grads[step] = [p.grad.detach().clone() for p in params]
    opt.step()
    if step in (2000, 2001, 2010, 2100): snap[step] = state()
def replay(w, mm, vv, gr, step):
    """one AdamW step in float32 on the same device, same operation order as torch.optim.AdamW"""
    out_w, out_m, out_v = [], [], []
    bc1 = 1 - B1 ** step; bc2 = 1 - B2 ** step; step_size = LR / bc1; bc2s = math.sqrt(bc2)
    for p, a, b, gg in zip(w, mm, vv, gr):
        p = p.clone().mul_(1 - LR * WD); a = a.clone().lerp_(gg, 1 - B1); b = b.clone().mul_(B2).addcmul_(gg, gg, value=1 - B2)
        den = (b.sqrt() / bc2s).add_(EPS); p.addcdiv_(a, den, value=-step_size); out_w.append(p); out_m.append(a); out_v.append(b)
    return out_w, out_m, out_v
def bits_equal(A, Bq): return sum(int((a.view(-1).cpu().numpy().view(np.uint32) == b.view(-1).cpu().numpy().view(np.uint32)).sum()) for a, b in zip(A, Bq))
n = sum(p.numel() for p in params); res = {}
for target in (2001, 2010, 2100):
    w, mm, vv = snap[2000]
    for s in range(2001, target + 1): w, mm, vv = replay(w, mm, vv, grads[s], s)
    ew, em, ev = bits_equal(w, snap[target][0]), bits_equal(mm, snap[target][1]), bits_equal(vv, snap[target][2])
    res[target - 2000] = (ew / n, em / n, ev / n)
    print(f"{target-2000:4d} step(s) replayed from the gradients: weights bit-identical {100*ew/n:.4f}%, first moment {100*em/n:.4f}%, second moment {100*ev/n:.4f}%", flush=True)
# what must be stored per step: the gradient. How compressible is one gradient?
gflat = np.concatenate([x.cpu().numpy().ravel() for x in grads[2001]]).astype("<f4")
gz = bench.zipnn_single(gflat.tobytes(), "float32")[0]
sh = sum((np.linalg.svd(x.cpu().numpy().astype(np.float64), compute_uv=False)[:8] ** 2).sum() for x in grads[2001] if x.ndim == 2) / sum(float((x.double() ** 2).sum()) for x in grads[2001] if x.ndim == 2)
wz = sum(bench.zipnn_single(np.concatenate([x.cpu().numpy().ravel() for x in snap[2001][k]]).astype("<f4").tobytes(), "float32")[0] for k in range(3))
print(f"one gradient tensor set, single-file coded: {8*gz/n:.2f} bits per weight; share of its energy in 8 shared directions: {100*sh:.0f}%")
print(f"a full checkpoint (weights + 2 moments) single-file coded: {8*wz/n:.2f} bits per weight -> per-step cost falls to {100*gz/wz:.0f}% of that if replay is exact")
json.dump({"replay_exact": res, "grad_bits": 8 * gz / n, "full_ckpt_bits": 8 * wz / n, "grad_top8": float(sh)}, open("C:/tmp/industry/checkpoints/out/replay1.json", "w"))
print("REPLAY DONE")
