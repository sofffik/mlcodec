"""Exact per-step checkpoint by replay + correction, on a second GPU type with a real model and real text.
Pythia-160m (EleutherAI, pretrained) continued on WikiText-2, bf16 autocast, fp32 master weights. Variants:
  adamw_fused_bf16g   fused AdamW, gradients rounded to bf16 (as DeepSpeed bf16)
  adamw_fused_fp32g   fused AdamW, fp32 gradients
  adamw_foreach_fp32g foreach (multi-tensor) AdamW, fp32 gradients
  sgdm_foreach_fp32g  SGD with momentum 0.9, foreach, fp32 gradients
For each: warm-up, then capture consecutive steps; on the CPU replay each step with torch's single-tensor optimizer
and code the real GPU state against the replay with mlcodec. Bytes per parameter; every tensor decoded bit for bit.
usage: colab_replay.py <work dir> <mlcodec dir or ""> [variants comma-separated]"""
import os, sys, json, time, gc
import numpy as np, torch
W = sys.argv[1]; os.makedirs(W, exist_ok=True)
if len(sys.argv) > 2 and sys.argv[2]: sys.path.insert(0, sys.argv[2])
import mlcodec
VARS = (sys.argv[3] if len(sys.argv) > 3 else "adamw_fused_bf16g,adamw_fused_fp32g,adamw_foreach_fp32g,sgdm_foreach_fp32g").split(",")
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
SMOKE = os.environ.get("SMOKE") == "1"
WARM, CAP, B, T = (2, 2, 2, 64) if SMOKE else (20, 3, 8, 512)
MODEL = "EleutherAI/pythia-70m" if SMOKE else "EleutherAI/pythia-160m"
tok = AutoTokenizer.from_pretrained(MODEL)
text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"])
ids = torch.tensor(tok(text[:6_000_000])["input_ids"]); print("tokens available:", ids.numel(), flush=True)
def flat(ts): return torch.cat([t.detach().reshape(-1).float().cpu() for t in ts]).numpy()
def c(a, ref=None):
    if a.dtype == np.int16:
        x = torch.from_numpy(a.copy()).view(torch.bfloat16); b = mlcodec.compress(x, level=1, threads=8)
        d = mlcodec.decompress(b, "bfloat16", a.shape, threads=8); d = d.view(torch.int16).numpy() if torch.is_tensor(d) else np.asarray(d).view(np.int16)
    else:
        b = mlcodec.compress(a, ref=ref, level=1, threads=8); d = np.asarray(mlcodec.decompress(b, str(a.dtype), a.shape, ref=ref, threads=8))
    assert np.array_equal(d.view(np.uint8), a.view(np.uint8)), "round trip failed"; return len(b)
def ulps(a, b):
    ia, ib = a.view(np.int32).astype(np.int64), b.view(np.int32).astype(np.int64)
    ia = np.where(ia < 0, -(ia & 0x7FFFFFFF), ia); ib = np.where(ib < 0, -(ib & 0x7FFFFFFF), ib); d = np.abs(ia - ib)
    return "%.1f%% exact / %.2f%% within 1 ulp" % (100 * (d == 0).mean(), 100 * (d <= 1).mean())
OUT = os.path.join(W, "replay_results.txt")
def say(s): print(s, flush=True); open(OUT, "a").write(s + "\n")
say("=== %s, torch %s, mlcodec %s, %s" % (time.strftime("%Y-%m-%d %H:%M"), torch.__version__, mlcodec.__version__, torch.cuda.get_device_name(0)))
for var in VARS:
    torch.manual_seed(0); g0 = torch.Generator().manual_seed(1)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).cuda(); model.train()
    params = [p for p in model.parameters() if p.requires_grad]; n = sum(p.numel() for p in params)
    sgd = var.startswith("sgdm"); kw = dict(fused=True) if var.startswith("adamw_fused") else dict(foreach=True)
    HP = dict(lr=0.01, momentum=0.9, weight_decay=0.0) if sgd else dict(lr=1e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    if var.startswith("ds_"):                       # DeepSpeed's CUDA FusedAdam (what DeepSpeed training uses), AdamW mode
        from deepspeed.ops.adam import FusedAdam; opt = FusedAdam(params, adam_w_mode=True, **HP)
    elif var.startswith("te_"):                     # NVIDIA Transformer Engine FusedAdam (Megatron / NeMo)
        from transformer_engine.pytorch.optimizers import FusedAdam; opt = FusedAdam(params, adam_w_mode=True, **HP)
    else:
        opt = (torch.optim.SGD if sgd else torch.optim.AdamW)(params, **HP, **kw)
    caps = []
    for step in range(1, WARM + CAP + 1):
        st = torch.randint(0, ids.numel() - T - 1, (B,), generator=g0); x = torch.stack([ids[s:s + T + 1] for s in st]).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16): loss = model(x[:, :-1], labels=x[:, :-1]).loss
        opt.zero_grad(set_to_none=True); loss.backward()
        if "bf16g" in var:
            for p in params: p.grad.copy_(p.grad.to(torch.bfloat16).float())
        if step > WARM:
            gk = flat([p.grad for p in params]); caps[-1]["g"] = gk
        opt.step()
        if step >= WARM:
            s = [opt.state[p] for p in params]
            rec = {"w": flat(params), "step": None if sgd else float(s[0].get("step", opt.param_groups[0].get("step", step)))}
            if sgd: rec["buf"] = flat([q["momentum_buffer"] for q in s])
            else: rec["m"] = flat([q["exp_avg"] for q in s]); rec["v"] = flat([q["exp_avg_sq"] for q in s])
            caps.append(rec)
    del model, opt, params; gc.collect(); torch.cuda.empty_cache()
    say("--- %s: %.1f M parameters, loss %.3f, %s" % (var, n / 1e6, loss.item(), json.dumps({k: v for k, v in HP.items()})))
    for i in range(1, len(caps)):
        a, b = caps[i - 1], caps[i]; g = torch.from_numpy(a["g"]) if "g" in a else None
        g = torch.from_numpy(caps[i - 1].pop("g")) if g is not None else None
        p = torch.from_numpy(a["w"].copy()).requires_grad_(); t0 = time.time()
        if sgd:
            o = torch.optim.SGD([p], foreach=False, **HP); o.state[p] = {"momentum_buffer": torch.from_numpy(a["buf"].copy())}
        else:
            o = torch.optim.AdamW([p], foreach=False, fused=False, **HP); o.state[p] = {"step": torch.tensor(a["step"]), "exp_avg": torch.from_numpy(a["m"].copy()), "exp_avg_sq": torch.from_numpy(a["v"].copy())}
        p.grad = g; o.step(); tr = time.time() - t0
        keys = ["w", "buf"] if sgd else ["w", "m", "v"]
        rep = {"w": p.detach().numpy()}
        for k in keys[1:]: rep[k] = o.state[p][{"buf": "momentum_buffer", "m": "exp_avg", "v": "exp_avg_sq"}[k]].numpy()
        gb = g.to(torch.bfloat16).view(torch.int16).numpy() if "bf16g" in var else g.numpy()
        A = sum(c(b[k]) for k in keys); Dl = sum(c(b[k], a[k]) for k in keys); G = c(gb); R = {k: c(b[k], rep[k]) for k in keys}
        say("   step %d->%d: alone %.2f | delta %.2f | replay+grad %.2f bytes/param (gradient %.2f + corrections %s) | replay vs GPU: %s | CPU replay %.1f s" % (
            WARM + i - 1, WARM + i, A / n, Dl / n, (G + sum(R.values())) / n, G / n, " ".join("%s %.3f" % (k, R[k] / n) for k in keys),
            "; ".join("%s %s" % (k, ulps(rep[k], b[k])) for k in keys), tr))
        del rep, p, o
    del caps; gc.collect()
say("DONE (full fp32 state uncompressed: 12 bytes/param for AdamW, 8 for SGD with momentum)")
