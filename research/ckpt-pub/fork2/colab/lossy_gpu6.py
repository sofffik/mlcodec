"""Small optimizer state and 16-bit weights during training - on a GPU, at a scale the free CPU server cannot reach.
Experiment 1 'scratch': Pythia-160m architecture trained FROM SCRATCH on WikiText-103 (pretraining regime: lr 6e-4,
  warm-up, betas 0.9/0.95, weight decay 0.1, 16 x 512 tokens per step) - the regime where instability would show.
Experiment 2 'finetune': the biggest public Pythia that fits the GPU with exact AdamW in float32 (1.4b on >= 35 GB,
  410m otherwise), fine-tuned on WikiText-103 at lr 1e-5, 8 x 256 tokens per step.
Variants, the state cut after EVERY step (simulated: tensors stay float32 in memory, values are rounded, so the
memory saving is computed, not measured):
  exact   AdamW
  T16     weights 16 bits with one exponent per row (random rounding) + no first moments + second moments from
          row x column values: 16 bits per weight of weights + optimizer state instead of 96
  T12     the same with 12-bit weights
  D       weights exact, no first moments, second moments at 4 mantissa bits (random rounding)
Every finished (experiment, variant, seed) is appended to results.jsonl in OUT at once, and the summary text is rewritten
after each one, so a disconnect loses at most the run in progress.
usage: python lossy_gpu.py OUT_DIR [minutes for experiment 1] [minutes for experiment 2]"""
import json, math, os, sys, time, urllib.request
import numpy as np, torch
OUT = sys.argv[1]; BUD = [float(sys.argv[2]) if len(sys.argv) > 2 else 45.0, float(sys.argv[3]) if len(sys.argv) > 3 else 30.0]
SMOKE = bool(os.environ.get("SMOKE"))
os.makedirs(OUT, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "none"; mem = torch.cuda.get_device_properties(0).total_memory / 2 ** 30 if dev == "cuda" else 0.0
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True     # TF32 matrix products (8x faster on A100), the same for every variant; weights and state stay float32
LOG = open(os.path.join(OUT, "log.txt"), "a", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
say("\n==== start %s | GPU %s, %.0f GB | torch %s" % (time.strftime("%Y-%m-%d %H:%M"), gpu, mem, torch.__version__))

# ---------------- data
def load_ids():
    if SMOKE:
        r = np.random.default_rng(0); return torch.from_numpy(np.minimum(r.zipf(1.2, 400000) - 1, 1999).astype(np.int64)), torch.from_numpy(np.minimum(r.zipf(1.2, 60000) - 1, 1999).astype(np.int64))
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    cache = os.path.join(OUT, "wt103_pythia_ids.npz")
    if os.path.exists(cache):
        z = np.load(cache); return torch.from_numpy(z["train"].astype(np.int64)), torch.from_numpy(z["val"].astype(np.int64))
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m"); base = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/"
    def get(name, limit):
        path = "/content/" + name if os.path.isdir("/content") else name
        if not os.path.exists(path): urllib.request.urlretrieve(base + name, path)
        texts = [t for t in pq.read_table(path, columns=["text"]).column("text").to_pylist() if t and t.strip()]; out = []; n = 0
        for i in range(0, len(texts), 20000):
            for x in tok(texts[i:i + 20000], add_special_tokens=False)["input_ids"]: out.append(np.asarray(x, np.int32)); n += len(x)
            if n >= limit: break
        return np.concatenate(out)[:limit]
    tr = get("train-00000-of-00002.parquet", 60_000_000); va = get("validation-00000-of-00001.parquet", 2_000_000)
    np.savez(cache, train=tr, val=va); say("WikiText-103: %.1f M training tokens, %.1f M held-out tokens (tokenised once, cached in OUT)" % (tr.size / 1e6, va.size / 1e6))
    return torch.from_numpy(tr.astype(np.int64)), torch.from_numpy(va.astype(np.int64))
TRAIN, VAL = load_ids()

# ---------------- models
def make_model(kind, name):
    if SMOKE:
        class _M(torch.nn.Module):
            def __init__(s):
                super().__init__(); s.e = torch.nn.Embedding(2000, 64); s.h = torch.nn.Linear(64, 64); s.l = torch.nn.Linear(64, 2000)
            def forward(s, x, labels=None):
                o = s.l(torch.tanh(s.h(s.e(x)))); r = type("R", (), {})(); r.loss = torch.nn.functional.cross_entropy(o[:, :-1].reshape(-1, 2000), labels[:, 1:].reshape(-1)); return r
        torch.manual_seed(0); return _M()
    from transformers import AutoConfig, AutoModelForCausalLM
    if kind == "scratch":
        torch.manual_seed(0); return AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(name)).float()
    return AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)

# ---------------- the state cuts
def factored(v):
    r = v.mean(dim=1, keepdim=True); c = v.mean(dim=0, keepdim=True); return r * c / v.mean().clamp_min(1e-38)
def cut_bits(t, k, gen):
    sh = 23 - k; bits = t.view(torch.int32)
    bits.add_(torch.randint(0, 1 << sh, bits.shape, generator=gen, dtype=torch.int32, device=t.device)); bits.bitwise_and_(~((1 << sh) - 1))
def row_fixed(p, bits, gen):
    mx = p.abs().amax(dim=1, keepdim=True) if p.dim() == 2 else p.abs().max()
    q = torch.pow(2.0, torch.ceil(torch.log2(mx.clamp_min(1e-30))) - (bits - 1)); r = p / q; fl = torch.floor(r)
    fl.add_((torch.rand(r.shape, generator=gen, device=p.device) < (r - fl)).to(r.dtype)).clamp_(-(2 ** (bits - 1)) + 1, 2 ** (bits - 1) - 1); p.copy_(fl * q)
BITS = {"exact": "32+64", "T16": "16+0", "T12": "12+0", "D": "32+13", "W16": "16+64", "M0": "32+32", "VF": "32+32", "T16m8": "16+8", "M8": "32+40", "M0clip": "32+32", "T12clip": "12+0", "T12m8": "12+8", "T12mom200": "12+32 then 12+0", "T12mom400": "12+32 then 12+0", "mom400": "32+64 then 32+32", "T16mx": "16+32 (m lossless-compressible)", "T12mx": "12+32 (m lossless-compressible)"}
SWITCH = {"T12mom200": 200, "T12mom400": 400, "mom400": 400}

CUSTOM = {"M0clip": (False, None), "T12clip": (True, 12)}       # (row x column second moments, weight bits); no first moments, update clipping
def custom_step(ps, cs, lr, wd, b2, gr, fact, wbits, eps=1e-8):
    for p in ps:
        g = p.grad
        if g is None: continue
        st = cs.setdefault(id(p), {"t": 0}); st["t"] += 1; bc = 1 - b2 ** st["t"]; g2 = g * g
        if fact and p.dim() == 2:
            if "r" not in st: st["r"] = torch.zeros(p.shape[0], 1, device=p.device); st["c"] = torch.zeros(1, p.shape[1], device=p.device)
            st["r"].mul_(b2).add_(g2.mean(dim=1, keepdim=True), alpha=1 - b2); st["c"].mul_(b2).add_(g2.mean(dim=0, keepdim=True), alpha=1 - b2)
            vh = st["r"] * st["c"] / st["r"].mean().clamp_min(1e-38)
        else:
            if "v" not in st: st["v"] = torch.zeros_like(p)
            st["v"].mul_(b2).add_(g2, alpha=1 - b2); vh = st["v"]
        u = g / ((vh / bc).sqrt() + eps); u.div_(max(1.0, float(u.pow(2).mean().sqrt())))
        p.data.mul_(1 - lr * wd); p.data.add_(u, alpha=-lr)
        if wbits: row_fixed(p.data, wbits, gr)

def run(cfg, model, W0, variant, seed, steps, evals, val):
    model.load_state_dict(W0); ps = [p for p in model.parameters() if p.requires_grad]
    b1 = 0.0 if variant in ("T16", "T12", "D", "M0", "M0clip", "T12clip") else cfg["b1"]; cs = {}
    opt = torch.optim.AdamW(ps, lr=cfg["lr"], betas=(b1, cfg["b2"]), eps=1e-8, weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / cfg["warm"])) if cfg["warm"] else None
    g = torch.Generator().manual_seed(seed); gr = torch.Generator(device=dev).manual_seed(1000 + seed); out = {}; tl = []
    NB, L = cfg["batch"]
    for s in range(steps + 1):
        if s in evals:
            model.eval()
            with torch.no_grad(): out[s] = float(np.mean([float(model(x, labels=x).loss) for x in val]))
            model.train()
            if not math.isfinite(out[s]): break
        if s == steps: break
        off = torch.randint(0, len(TRAIN) - L - 1, (NB,), generator=g); x = torch.stack([TRAIN[o:o + L] for o in off]).to(dev)
        loss = model(x, labels=x).loss; loss.backward()
        if cfg.get("clip"): torch.nn.utils.clip_grad_norm_(ps, cfg["clip"])
        if variant in CUSTOM: custom_step(ps, cs, opt.param_groups[0]["lr"], cfg["wd"], cfg["b2"], gr, *CUSTOM[variant])
        else: opt.step()
        opt.zero_grad(set_to_none=True)
        if sched: sched.step()
        if variant in SWITCH and s + 1 == SWITCH[variant]:
            for gp in opt.param_groups: gp["betas"] = (0.0, cfg["b2"])
        tl.append(float(loss))
        with torch.no_grad():
            if variant in ("T16", "T12", "W16", "T16m8", "T12m8", "T12mom200", "T12mom400", "T16mx", "T12mx"):
                for p in ps: row_fixed(p.data, 12 if variant in ("T12", "T12m8", "T12mom200", "T12mom400", "T12mx") else 16, gr)
            for st in opt.state.values():
                v = st["exp_avg_sq"]
                if variant in ("T16", "T12", "VF", "T16m8", "T12m8", "T12mom200", "T12mom400", "T16mx", "T12mx") and v.dim() == 2: v.copy_(factored(v))
                elif variant == "D": cut_bits(v, 4, gr)
                if variant in ("T16m8", "M8", "T12m8"): cut_bits(st["exp_avg"], 8, gr)
    if os.environ.get("DUMP_M") and variant == os.environ.get("DUMP_VARIANT") and not os.path.exists(os.environ["DUMP_M"]):
        ms = [st["exp_avg"].detach().float().reshape(-1).cpu().numpy() for st in opt.state.values()]
        np.save(os.environ["DUMP_M"], np.concatenate(ms).astype(np.float32)); say("   first moments of %s saved to %s" % (variant, os.environ["DUMP_M"]))
    return out, tl

def experiment(kind, minutes):
    if kind == "scratch":
        name = "EleutherAI/pythia-160m"; cfg = dict(lr=6e-4, b1=0.9, b2=0.95, wd=0.1, warm=100, batch=(16, 512), clip=1.0)
    else:
        name = "EleutherAI/pythia-1.4b" if mem >= 35 else "EleutherAI/pythia-410m"; cfg = dict(lr=1e-5, b1=0.9, b2=0.999, wd=0.01, warm=0, batch=(8, 256), clip=None)
    if SMOKE: cfg["batch"] = (4, 32); cfg["warm"] = min(cfg["warm"], 5); cfg["lr"] = 1e-3 if kind == "finetune" else 3e-3
    model = make_model(kind, name).to(dev); model.train(); W0 = {k: v.detach().clone() for k, v in model.state_dict().items()}
    n = sum(p.numel() for p in model.parameters())
    gv = torch.Generator().manual_seed(99); NB, L = cfg["batch"]
    val = [torch.stack([VAL[o:o + L] for o in torch.randint(0, len(VAL) - L - 1, (NB,), generator=gv)]).to(dev) for _ in range(4 if SMOKE else 24)]
    t0 = time.time(); run(cfg, model, W0, "T16", 5, 5, (), val); per = (time.time() - t0) / 5
    t0 = time.time(); run(cfg, model, W0, "exact", 5, 0, (0,), val); tv = time.time() - t0
    variants = os.environ.get("VARIANTS", "exact,T16,T12,D").split(","); seeds = [int(x) for x in os.environ.get("SEEDS", "11,12").split(",")]
    steps = 3000 if kind == "scratch" else 600
    while steps > 200 and len(variants) * len(seeds) * (per * steps + 5 * tv) > minutes * 60: steps -= 50
    steps = int(os.environ.get("FIXED_STEPS", steps))
    evals = tuple(sorted({0, steps // 8, steps // 4, steps // 2, steps}))
    say("\n######## %s: %s, %.0f M parameters, %d x %d tokens per step, lr %g; %.2f s per step, %.1f s per evaluation -> %d steps x %d variants x %d data orders" % (
        kind, name, n / 1e6, NB, L, cfg["lr"], per, tv, steps, len(variants), len(seeds)))
    R = {}
    for seed in seeds:
        for v in variants:
            t1 = time.time(); out, tl = run(cfg, model, W0, v, seed, steps, evals, val); R[v, seed] = out
            rec = dict(exp=kind, model=name, variant=v, seed=seed, steps=steps, lr=cfg["lr"], batch=cfg["batch"], held_out=out, train_loss_last50=float(np.mean(tl[-50:])) if tl else None, seconds=round(time.time() - t1), gpu=gpu)
            rec["tag"] = os.environ.get("TAG", "")
            with open(os.path.join(OUT, "results.jsonl"), "a", encoding="utf-8") as f: f.write(json.dumps(rec) + "\n")
            say("   %-8s data order %d: held-out loss %s  (%.0f s)" % (v, seed, "  ".join("%d:%.4f" % (k, out[k]) for k in sorted(out)), time.time() - t1))
        summary(kind, name, R, evals, seeds, variants)
def summary(kind, name, R, evals, seeds, variants):
    done = [s for s in seeds if all((v, s) in R for v in variants)]
    if not done: return
    lines = ["%s (%s), data orders done: %s" % (kind, name, done)]
    last = evals[-1]
    for s in evals:
        vals = [R["exact", sd].get(s, float("nan")) for sd in done]; lines.append("   exact AdamW after %5d steps: %s   spread %.4f" % (s, "  ".join("%.4f" % x for x in vals), max(vals) - min(vals)))
    gain = float(np.mean([R["exact", sd][0] - R["exact", sd].get(last, float("nan")) for sd in done]))
    lines.append("   exact training lowered the held-out loss by %.4f" % gain)
    for v in variants[1:]:
        cells = []
        for s in evals[1:]:
            d = [R[v, sd].get(s, float("nan")) - R["exact", sd].get(s, float("nan")) for sd in done]; cells.append("+%d: %+.4f [%s]" % (s, float(np.mean(d)), " ".join("%+.3f" % x for x in d)))
        kept = float(np.mean([R[v, sd][0] - R[v, sd].get(last, float("nan")) for sd in done])) / gain if gain else float("nan")
        lines.append("   %-5s %5s bits   %s   progress kept %5.1f%%" % (v, BITS[v], "   ".join(cells), 100 * kept))
    txt = "\n".join(lines); say(txt)
    with open(os.path.join(OUT, "summary_%s%s.txt" % (kind, os.environ.get("TAG", ""))), "w", encoding="utf-8") as f: f.write(txt + "\n")

for i, kind in enumerate(os.environ.get("EXPS", "scratch,finetune").split(",")):
    try: experiment(kind, BUD[i] if not SMOKE else 0.3)
    except Exception as e:
        import traceback; say("EXPERIMENT %s FAILED: %r" % (kind, e)); say(traceback.format_exc()[-1500:])
    if dev == "cuda": torch.cuda.empty_cache()
say("==== all done %s" % time.strftime("%Y-%m-%d %H:%M"))
