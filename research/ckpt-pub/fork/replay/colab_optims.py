"""Replay + correction for OTHER optimizers. Same setting as colab_replay.py (Pythia-160m on WikiText-2, bf16 autocast,
fp32 master weights, fp32 gradients, a T4), but generic: the GPU runs each optimizer in its multi-tensor (foreach)
form; the CPU replays it per parameter with foreach=False, starting from a copy of every state entry. Works for
optimizers whose state is not one vector per parameter (Adafactor keeps row / column statistics).
usage: colab_optims.py <work dir> [names comma-separated]"""
import os, sys, json, time, gc, inspect
import numpy as np, torch
import mlcodec
W = sys.argv[1]; os.makedirs(W, exist_ok=True)
class Lion(torch.optim.Optimizer):                    # Chen et al. 2023, written with plain tensor ops (same code on GPU and CPU)
    def __init__(s, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0, **_): super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))
    @torch.no_grad()
    def step(s):
        for gr in s.param_groups:
            b1, b2 = gr["betas"]
            for p in gr["params"]:
                if p.grad is None: continue
                st = s.state[p]
                if "exp_avg" not in st: st["exp_avg"] = torch.zeros_like(p)
                m = st["exp_avg"]; c = m.mul(b1).add_(p.grad, alpha=1 - b1)
                p.mul_(1 - gr["lr"] * gr["weight_decay"]).add_(c.sign_(), alpha=-gr["lr"]); m.mul_(b2).add_(p.grad, alpha=1 - b2)
O = {"rmsprop": (torch.optim.RMSprop, dict(lr=1e-5, alpha=0.99, eps=1e-8)), "nadam": (torch.optim.NAdam, dict(lr=1e-4, weight_decay=0.01)),
     "radam": (torch.optim.RAdam, dict(lr=1e-4)), "adagrad": (torch.optim.Adagrad, dict(lr=1e-3)), "adamax": (torch.optim.Adamax, dict(lr=1e-4)),
     "sgd_nesterov": (torch.optim.SGD, dict(lr=0.01, momentum=0.9, nesterov=True)), "lion": (Lion, dict(lr=1e-5, weight_decay=0.1))}
if hasattr(torch.optim, "Adafactor"): O["adafactor"] = (torch.optim.Adafactor, dict(lr=1e-3))
NAMES = (sys.argv[2] if len(sys.argv) > 2 else ",".join(O)).split(",")
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
SMOKE = os.environ.get("SMOKE") == "1"
WARM, CAP, B, T = (2, 2, 2, 64) if SMOKE else (20, 3, 8, 512)
MODEL = "EleutherAI/pythia-70m" if SMOKE else "EleutherAI/pythia-160m"
tok = AutoTokenizer.from_pretrained(MODEL)
ids = torch.tensor(tok("\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"])[:6_000_000])["input_ids"])
def c(a, ref=None):
    b = mlcodec.compress(a, ref=ref, level=1, threads=8); d = np.asarray(mlcodec.decompress(b, "float32", a.shape, ref=ref, threads=8))
    assert np.array_equal(d.view(np.uint8), a.view(np.uint8)), "round trip failed"; return len(b)
def ulps(a, b):
    ia, ib = a.view(np.int32).astype(np.int64), b.view(np.int32).astype(np.int64)
    ia = np.where(ia < 0, -(ia & 0x7FFFFFFF), ia); ib = np.where(ib < 0, -(ib & 0x7FFFFFFF), ib); d = np.abs(ia - ib)
    return "%.1f%%/%.2f%%" % (100 * (d == 0).mean(), 100 * (d <= 1).mean())
def snap(opt, params):
    return {"w": [p.detach().float().cpu().clone() for p in params],
            "st": [{k: (v.detach().cpu().clone() if torch.is_tensor(v) else v) for k, v in opt.state[p].items()} for p in params]}
def cat(ts): return torch.cat([t.reshape(-1).float() for t in ts]).numpy() if ts else np.zeros(0, np.float32)
def tkeys(s): return sorted({k for st in s["st"] for k, v in st.items() if torch.is_tensor(v) and v.numel() > 1})
OUT = os.path.join(W, "optims_results.txt")
def say(s): print(s, flush=True); open(OUT, "a").write(s + "\n")
say("=== %s, torch %s, mlcodec %s, %s; correct%%/within-1-ulp%% shown per tensor kind" % (time.strftime("%Y-%m-%d %H:%M"), torch.__version__, mlcodec.__version__, torch.cuda.get_device_name(0)))
for name in NAMES:
    try:
        Cls, HP = O[name]; torch.manual_seed(0); g0 = torch.Generator().manual_seed(1)
        model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).cuda(); model.train()
        params = [p for p in model.parameters() if p.requires_grad]; n = sum(p.numel() for p in params)
        fe = "foreach" in inspect.signature(Cls.__init__).parameters
        opt = Cls(params, **HP, **({"foreach": True} if fe else {}))
        caps = []
        for step in range(1, WARM + CAP + 1):
            st = torch.randint(0, ids.numel() - T - 1, (B,), generator=g0); x = torch.stack([ids[s:s + T + 1] for s in st]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16): loss = model(x[:, :-1], labels=x[:, :-1]).loss
            opt.zero_grad(set_to_none=True); loss.backward()
            if step > WARM: caps[-1]["g"] = [p.grad.detach().cpu().clone() for p in params]
            opt.step()
            if step >= WARM: caps.append(snap(opt, params))
        del model, opt, params; gc.collect(); torch.cuda.empty_cache()
        say("--- %s (%s on the GPU): %.1f M parameters, loss %.3f, %s" % (name, "foreach" if fe else "per-tensor", n / 1e6, loss.item(), json.dumps(HP)))
        for i in range(1, len(caps)):
            a, b = caps[i - 1], caps[i]
            cps = [w.clone().requires_grad_() for w in a["w"]]
            o = Cls(cps, **HP, **({"foreach": False} if fe else {}))
            for cp, st, g in zip(cps, a["st"], a["g"]): o.state[cp] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()}; cp.grad = g
            t0 = time.time(); o.step(); tr = time.time() - t0
            rep = {"w": cat([p.detach() for p in cps])}; real = {"w": cat(b["w"])}; prev = {"w": cat(a["w"])}
            for k in tkeys(b):
                rep[k] = cat([o.state[cp][k] for cp in cps if k in o.state[cp]]); real[k] = cat([st[k] for st in b["st"] if k in st]); prev[k] = cat([st[k] for st in a["st"] if k in st])
            G = c(cat(a.pop("g"))); A = sum(c(real[k]) for k in real); Dl = sum(c(real[k], prev[k]) for k in real if prev[k].shape == real[k].shape)
            R = {k: c(real[k], rep[k]) for k in real}
            say("   step %d->%d: alone %.2f | delta %.2f | replay+grad %.2f bytes/param (gradient %.2f + corrections %s) | replay vs GPU %s | CPU replay %.1f s" % (
                WARM + i - 1, WARM + i, A / n, Dl / n, (G + sum(R.values())) / n, G / n, " ".join("%s %.3f" % (k, R[k] / n) for k in R),
                " ".join("%s %s" % (k, ulps(rep[k], real[k])) for k in R), tr))
            del cps, o, rep, real, prev
        del caps; gc.collect()
    except Exception as e:
        say("--- %s: FAILED %r" % (name, e)); gc.collect(); torch.cuda.empty_cache()
say("DONE optimizers")
