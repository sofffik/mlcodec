"""Checks for fused_opt.py on the GPU, results line by line into OUT/log.txt and OUT/results.jsonl.
1. kernel vs the same step in PyTorch, random rounding off, 5 steps, all first-moment modes: largest difference in
   units of one bfloat16 step of the weight.
2. Pythia-160m from scratch (the ablation's setup: lr 6e-4, warm-up 100, betas 0.9/0.95, wd 0.1, 16 x 512 tokens,
   800 steps, 2 data orders): exact AdamW (float32, clip 1.0) | amp = usual mixed precision (bf16 compute, float32
   master + AdamW, clip 1.0) | K2 kernel, bf16 weights + bf16 first moments | R2 the same in PyTorch | K1 kernel with
   int8 first moments. Held-out loss, step time, peak memory.
3. Pythia-1.4b, 8 x 256 tokens, 20 steps: peak memory and step time of float32 AdamW, amp and K2.
usage: python test_fused.py OUT [parts, e.g. 1,2,3]"""
import json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fused_opt import CompactAdam
OUT = sys.argv[1]; PARTS = (sys.argv[2] if len(sys.argv) > 2 else "1,2,3").split(","); os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "log.txt"), "a", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
def save(rec):
    with open(os.path.join(OUT, "results.jsonl"), "a", encoding="utf-8") as f: f.write(json.dumps(rec) + "\n")
dev = "cuda"; torch.backends.cuda.matmul.allow_tf32 = True
say("\n==== start %s | %s | torch %s" % (time.strftime("%Y-%m-%d %H:%M"), torch.cuda.get_device_name(0), torch.__version__))

if "1" in PARTS:
    say("1. kernel vs PyTorch, random rounding off, 5 steps:")
    for mode in (0, 2, 1):
        diffs = []
        for use_k in (True, False):
            torch.manual_seed(0); lin = torch.nn.Linear(1000, 513, bias=False).to(dev, torch.bfloat16)
            opt = CompactAdam(lin, lr=1e-3, m_mode=mode, sr=False, use_kernel=use_k); x = torch.randn(64, 1000, device=dev, dtype=torch.bfloat16)
            for _ in range(5): lin(x).float().pow(2).mean().backward()
            diffs.append(lin.weight.detach().float().clone())
        dd = (diffs[0] - diffs[1]).abs(); ulp = diffs[1].abs().clamp_min(1e-30) * 2 ** -7; big = diffs[1].abs() > 1e-3
        say("   first moments mode %d: %.4f%% of weights differ; largest difference %.3g = %.2f learning rates; among weights above 1e-3 the largest is %.2f bfloat16 steps" % (
            mode, 100 * float((dd > 0).float().mean()), float(dd.max()), float(dd.max()) / 1e-3, float((dd / ulp)[big].max()) if bool(big.any()) else 0.0))
        save(dict(part=1, m_mode=mode, share_differ=float((dd > 0).float().mean()), max_abs=float(dd.max())))

if "2" in PARTS or "3" in PARTS:
    from transformers import AutoConfig, AutoModelForCausalLM
    z = np.load("/content/out/wt103_pythia_ids.npz"); TRAIN = torch.from_numpy(z["train"].astype(np.int64)); VAL = torch.from_numpy(z["val"].astype(np.int64))

def batches(seed, nb, L):
    g = torch.Generator().manual_seed(seed)
    while True:
        off = torch.randint(0, len(TRAIN) - L - 1, (nb,), generator=g); yield torch.stack([TRAIN[o:o + L] for o in off]).to(dev)

def train(variant, seed, steps, evals, name, scratch, nb, L, lr, warm, b2, wd, val):
    torch.manual_seed(0)
    cfg = AutoConfig.from_pretrained(name)
    if variant in ("K2", "R2", "K1"):
        model = (AutoModelForCausalLM.from_config(cfg) if scratch else AutoModelForCausalLM.from_pretrained(name)).to(dev, torch.bfloat16)
        opt = CompactAdam(model, lr=lr, b1=0.9, b2=b2, wd=wd, m_mode=1 if variant == "K1" else 2, sr=True, use_kernel=variant != "R2", seed=seed); torch_opt = None
    else:
        model = (AutoModelForCausalLM.from_config(cfg) if scratch else AutoModelForCausalLM.from_pretrained(name)).to(dev, torch.float32)
        torch_opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, b2), weight_decay=wd); opt = None
    model.train(); it = batches(seed, nb, L); out = {}; t_train = 0.0; torch.cuda.reset_peak_memory_stats(); n_steps = 0
    for s in range(steps + 1):
        if s in evals:
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(variant == "amp")):
                out[s] = float(np.mean([float(model(x, labels=x).loss) for x in val]))
            model.train()
        if s == steps: break
        cur = lr * min(1.0, (s + 1) / warm) if warm else lr
        x = next(it); torch.cuda.synchronize(); t0 = time.time()
        if opt is not None:
            opt.set_lr(cur); model(x, labels=x).loss.backward()
        else:
            for gp in torch_opt.param_groups: gp["lr"] = cur
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(variant == "amp")):
                loss = model(x, labels=x).loss
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); torch_opt.step(); torch_opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); t_train += time.time() - t0; n_steps += 1
    peak = torch.cuda.max_memory_allocated() / 2 ** 30; sb = opt.state_bytes() if opt else sum(sum(t.numel() * t.element_size() for t in s.values() if torch.is_tensor(t)) for s in torch_opt.state.values())
    nparam = sum(p.numel() for p in model.parameters()); wbytes = sum(p.numel() * p.element_size() for p in model.parameters())
    del model, opt, torch_opt; torch.cuda.empty_cache()
    return out, peak, t_train / max(1, n_steps), sb * 8 / nparam, wbytes * 8 / nparam

if "2" in PARTS:
    name = "EleutherAI/pythia-160m"; NB, L = 16, 512; steps = 800; evals = (0, 100, 200, 400, 800)
    gv = torch.Generator().manual_seed(99); val = [torch.stack([VAL[o:o + L] for o in torch.randint(0, len(VAL) - L - 1, (NB,), generator=gv)]).to(dev) for _ in range(24)]
    say("2. Pythia-160m from scratch, 800 steps:")
    R = {}
    SEEDS = [int(x) for x in os.environ.get("SEEDS", "11,12").split(",")]
    for seed in SEEDS:
        for v in os.environ.get("FVARIANTS", "exact,amp,K2,R2,K1").split(","):
            out, peak, st, sbits, wbits = train(v, seed, steps, evals, name, True, NB, L, 6e-4, 100, 0.95, 0.1, val); R[v, seed] = out
            say("   %-5s data order %d: %s | %.3f s/step | peak %.2f GB | weights %.0f + optimizer state %.1f bits per weight" % (v, seed, "  ".join("%d:%.4f" % (k, out[k]) for k in sorted(out)), st, peak, wbits, sbits))
            save(dict(part=2, variant=v, seed=seed, held_out=out, s_per_step=st, peak_gb=peak, state_bits=sbits, weight_bits=wbits))
    for v in [x for x in os.environ.get("FVARIANTS", "exact,amp,K2,R2,K1").split(",") if x != "exact"]:
        if not all((v, sd) in R and ("exact", sd) in R for sd in SEEDS): continue
        d = [R[v, sd][800] - R["exact", sd][800] for sd in SEEDS]
        say("   %-5s vs exact at 800 steps: %+.4f [%s]  " % (v, float(np.mean(d)), " ".join("%+.4f" % x for x in d)))

if "3" in PARTS:
    name = "EleutherAI/pythia-1.4b"; NB, L = 8, 256
    gv = torch.Generator().manual_seed(99); val = [torch.stack([VAL[o:o + L] for o in torch.randint(0, len(VAL) - L - 1, (NB,), generator=gv)]).to(dev) for _ in range(2)]
    say("3. Pythia-1.4b, 20 steps, memory and speed:")
    for v in ("exact", "amp", "K2"):
        try:
            out, peak, st, sbits, wbits = train(v, 11, 20, (0, 20), name, False, NB, L, 1e-5, 0, 0.999, 0.0, val)
            say("   %-5s peak %.2f GB | %.3f s/step | weights %.0f + optimizer state %.1f bits per weight | held-out %s" % (v, peak, st, wbits, sbits, out))
            save(dict(part=3, variant=v, peak_gb=peak, s_per_step=st, state_bits=sbits, weight_bits=wbits, held_out=out))
        except torch.OutOfMemoryError: say("   %-5s does not fit" % v); torch.cuda.empty_cache()
say("==== all done %s" % time.strftime("%Y-%m-%d %H:%M"))
