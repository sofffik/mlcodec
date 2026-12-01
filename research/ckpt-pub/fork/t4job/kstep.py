"""Exact replay over K > 1 steps. Pythia-160m continued on WikiText-2 (bf16 autocast, fp32 master weights, gradients
rounded to bf16), torch fused AdamW on this GPU. Per step: the gradient; a checkpoint every K steps stores K gradients
and ONE correction (real state vs K replayed steps from the state K steps earlier), against K single-step files.
Two replay recipes: the one this torch follows (exact) and a mismatched one (stands in for a kernel we cannot match).
usage: kstep.py <out dir>     (SMOKE=1: pythia-70m, 8 steps)"""
import os, sys, time, json
import numpy as np, torch
import mlcodec
from mlcodec import replay as R, as_bf16
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
W = sys.argv[1]; os.makedirs(W, exist_ok=True); SMOKE = os.environ.get("SMOKE") == "1"
WARM, CAP, B, T = (3, 8, 2, 128) if SMOKE else (20, 16, 8, 512); KS = (1, 4, 8) if SMOKE else (1, 4, 16)
MODEL = "EleutherAI/pythia-70m" if SMOKE else "EleutherAI/pythia-160m"
OUT = os.path.join(W, "kstep_results.txt")
def say(s): print(s, flush=True); open(OUT, "a").write(s + "\n")
tok = AutoTokenizer.from_pretrained(MODEL)
text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"])
ids = torch.tensor(tok(text[:6_000_000])["input_ids"])
torch.manual_seed(0); g0 = torch.Generator().manual_seed(1)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).cuda(); model.train()
names = [n for n, p in model.named_parameters() if p.requires_grad]; params = [p for n, p in model.named_parameters() if p.requires_grad]
NP = sum(p.numel() for p in params)
HP = dict(lr=1e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
opt = torch.optim.AdamW(params, fused=True, **HP)
say("=== %s, torch %s, mlcodec %s, %s, %s %.1fM params, warm %d, %d captured steps, K = %s" % (time.strftime("%Y-%m-%d %H:%M"), torch.__version__,
    mlcodec.__version__, torch.cuda.get_device_name(0), MODEL, NP / 1e6, WARM, CAP, KS))
def snap():
    out = {}
    for n, p in zip(names, params):
        s = opt.state[p]; out[n] = {"w": p.detach().cpu().numpy().reshape(-1).copy(), "m": s["exp_avg"].cpu().numpy().reshape(-1).copy(), "v": s["exp_avg_sq"].cpu().numpy().reshape(-1).copy()}
    return out
def csize(new, ref):     # correction bytes of one state against a replayed one; checks the round trip
    tot = 0; same = 0; cnt = 0
    for n in new:
        for k in ("w", "m", "v"):
            b = mlcodec.compress(new[n][k], ref=ref[n][k], level=1, threads=8); tot += len(b)
            d = np.asarray(mlcodec.decompress(b, "float32", new[n][k].shape, ref=ref[n][k], threads=8))
            assert np.array_equal(d.view(np.uint8), new[n][k].view(np.uint8)), "correction round trip failed"
            same += int(np.sum(new[n][k].view(np.int32) == ref[n][k].view(np.int32))); cnt += new[n][k].size
    return tot, same / cnt
RECIPES = ("adamw_fused32", "adamw_fused")
gbytes = 0; single = {r: [0, []] for r in RECIPES}; chain = {(r, K): None for r in RECIPES for K in KS if K > 1}
cres = {(r, K): [0, []] for r in RECIPES for K in KS if K > 1}; replay_s = 0.0
prev = None
for step in range(1, WARM + CAP + 1):
    st = torch.randint(0, ids.numel() - T - 1, (B,), generator=g0); x = torch.stack([ids[s:s + T + 1] for s in st]).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16): loss = model(x[:, :-1], labels=x[:, :-1]).loss
    opt.zero_grad(set_to_none=True); loss.backward()
    for p in params: p.grad.copy_(p.grad.to(torch.bfloat16).float())
    if step > WARM:
        t = step - WARM; grads = {n: p.grad.detach().cpu().numpy().reshape(-1).copy() for n, p in zip(names, params)}
    opt.step()
    if step == WARM: prev = snap()                                   # the state AFTER the last warm-up step
    if step <= WARM: continue
    new = snap()
    for n in names: gbytes += len(mlcodec.compress(as_bf16((grads[n].view(np.uint32) >> 16).astype(np.uint16)), level=1, threads=8))
    for r in RECIPES:
        sc = R.scalars(r, HP, step); t0 = time.perf_counter()
        rp = {n: R.replay(r, sc, prev[n], grads[n]) for n in names}; replay_s += time.perf_counter() - t0
        b, ex = csize(new, rp); single[r][0] += b; single[r][1].append(ex)
        for K in KS:
            if K == 1: continue
            if (t - 1) % K == 0: chain[(r, K)] = prev                   # chain starts from the full state K steps back
            chain[(r, K)] = {n: R.replay(r, sc, chain[(r, K)][n], grads[n]) for n in names}
            if t % K == 0:
                b, ex = csize(new, chain[(r, K)]); cres[(r, K)][0] += b; cres[(r, K)][1].append(ex); chain[(r, K)] = None
    prev = new
    say("  step %d done (loss %.3f)" % (step, loss.item()))
g = gbytes / CAP / NP
say("gradient (bf16, coded): %.4f bytes/param per step; CPU replay %.2f s per step and recipe" % (g, replay_s / CAP / len(RECIPES)))
for r in RECIPES:
    c1 = single[r][0] / CAP / NP
    say("%-14s K=1 : correction %.4f B/param per step -> total %.4f B/param per step; exact values %.2f%% (mean of %d)" % (r, c1, g + c1, 100 * np.mean(single[r][1]), CAP))
    for K in KS:
        if K == 1: continue
        n = len(cres[(r, K)][1]); per = cres[(r, K)][0] / n / NP
        say("%-14s K=%-2d: correction %.4f B/param per checkpoint (%.2fx K=1's), %.4f per step -> total %.4f B/param per step; exact values at the chain end %.2f%%" % (
            r, K, per, per / max(c1, 1e-12), per / K, g + per / K, 100 * np.mean(cres[(r, K)][1])))
say("KSTEP DONE")
