"""Does the C replay match torch's fused AdamW on THIS GPU? Pythia-160m on WikiText-2, bf16 autocast, fp32 master weights,
fp32 gradients, torch.optim.AdamW(fused=True). Captures 3 consecutive steps, replays each with replay.c on the CPU and
reports the exact-match rate on every value. Keeps a sample of the captured data (every 16th value) in <out>.
usage: colab_cgpu.py <out dir> <creplay dir>"""
import os, sys, json, time, gc, hashlib
import numpy as np, torch
OUT, CR = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True); sys.path.insert(0, CR)
import creplay
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
SMOKE = os.environ.get("SMOKE") == "1"
MODEL = "EleutherAI/pythia-70m" if SMOKE else "EleutherAI/pythia-160m"; WARM, CAP, B, T = (2, 2, 2, 64) if SMOKE else (20, 3, 8, 512)
RES = os.path.join(OUT, "results.txt")
def say(s): print(s, flush=True); open(RES, "a").write(s + "\n")
gpu = torch.cuda.get_device_name(0)
say("=== %s | %s | torch %s | CUDA %s | replay lib %s" % (time.strftime("%Y-%m-%d %H:%M"), gpu, torch.__version__, torch.version.cuda, os.path.basename(creplay.build())))
tok = AutoTokenizer.from_pretrained(MODEL)
text = ("The quick brown fox. " * 20000) if SMOKE else "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"])
ids = torch.tensor(tok(text[:6_000_000])["input_ids"])
torch.manual_seed(0); gen = torch.Generator().manual_seed(1)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).cuda(); model.train()
params = [p for p in model.parameters() if p.requires_grad]; n = sum(p.numel() for p in params)
HP = dict(lr=1e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
opt = torch.optim.AdamW(params, fused=True, **HP)
def flat(ts): return torch.cat([t.detach().reshape(-1).float().cpu() for t in ts]).numpy()
caps = []
for step in range(1, WARM + CAP + 1):
    st = torch.randint(0, ids.numel() - T - 1, (B,), generator=gen); x = torch.stack([ids[s:s + T + 1] for s in st]).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16): loss = model(x[:, :-1], labels=x[:, :-1]).loss
    opt.zero_grad(set_to_none=True); loss.backward()
    if step > WARM: caps[-1]["g"] = flat([p.grad for p in params])
    opt.step()
    if step >= WARM:
        s = [opt.state[p] for p in params]
        caps.append({"w": flat(params), "m": flat([q["exp_avg"] for q in s]), "v": flat([q["exp_avg_sq"] for q in s]), "step": float(s[0]["step"])})
del model, opt; gc.collect(); torch.cuda.empty_cache()
for i in range(1, len(caps)):
    a, b = caps[i - 1], caps[i]; k = slice(None, None, 64)
    np.savez(os.path.join(OUT, "pythia_step%d.npz" % (WARM + i)), w0=a["w"][k], m0=a["m"][k], v0=a["v"][k], g=a["g"][k], w1=b["w"][k], m1=b["m"][k], v1=b["v"][k], step=a["step"] + 1, hp=json.dumps(HP))
say("%s, %.1f M parameters, loss %.3f, fused AdamW %s" % (MODEL, n / 1e6, loss.item(), json.dumps(HP)))
allexact = True
for i in range(1, len(caps)):
    a, b = caps[i - 1], caps[i]
    sc = creplay.scalars("fused", HP["lr"], HP["betas"][0], HP["betas"][1], HP["eps"], HP["weight_decay"], a["step"] + 1)
    t0 = time.perf_counter(); rw, rm, rv = creplay.replay("fused", a["w"], a["m"], a["v"], a["g"], sc); dt = time.perf_counter() - t0
    r = {k: 100.0 * np.mean(x.view(np.int32) == b[k].view(np.int32)) for k, x in (("w", rw), ("m", rm), ("v", rv))}
    allexact &= all(x == 100.0 for x in r.values())
    bf16 = 100.0 * np.mean((a["g"].view(np.uint32) & 0xFFFF) == 0)
    say("   step %d->%d, all %d values: C replay = GPU  w %.4f%%  m %.4f%%  v %.4f%%  | replay %.2f s one thread | gradient values exactly bf16: %.2f%%" % (
        WARM + i - 1, WARM + i, a["w"].size, r["w"], r["m"], r["v"], dt, bf16))
    del rw, rm, rv
say("RESULT %s: %s" % (gpu, "100% on every value of every step" if allexact else "NOT 100% - see above"))
say("DONE")
