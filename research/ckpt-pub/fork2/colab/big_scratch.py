"""Longer and bigger: Pythia-1b architecture (about 1.0 B weights) trained FROM SCRATCH on WikiText-103, Pythia
tokenizer, the same schedule for every arm: lr 3e-4, warm-up 200, betas 0.9/0.95, weight decay 0.1, clip 1.0,
8 x 512 tokens per step, STEPS steps (default 4000). Held-out loss every 250 steps (16 batches).
Arms (the state cut after EVERY step, simulated in float32: accuracy, not memory)
  exact      AdamW float32
  T12m8      12-bit weights, one exponent per row, random rounding + first moments kept to 8 mantissa bits (about 16
             bits of storage) + second moments from row x column values  (about 28 bits per weight in all, of 96)
  T12q8      12-bit weights + first moments in REAL 8 bits: int8 with one scale per 256 values of a row, random
             rounding (the kernel's int8 mode) + second moments from row x column values  (about 20 bits in all)
  T12m8rc    the same as T12m8, second moments row x column times a 3-bit correction per weight (x1/16 ... x8), row and column
             sums put back to the true ones after the correction (the fix that passed in fine-tuning; ~31 bits in all)
  VR / VE8   v alone: row x column x 3-bit correction / v as its exponent only (8 bits per weight); T12m8e8 = W12 + M8 + VE8
  W12 / M8 / VF  one part of T12m8 alone (weights 12 bit / m 8 bit / v row x column); W arms also log, at steps
             100 1000 2000 3900, the Adam update measured in 12-bit grid cells per tensor kind (mat, emb, vec)
A checkpoint (model + optimizer + data position) is written to /content every 500 steps and the run resumes from it if
the PROCESS restarts; if the whole machine vanishes the run starts over (no storage outside the machine).
Every evaluation is appended to OUT/curve.jsonl at once; the finished run to OUT/results.jsonl.
env: ARM, SEED, STEPS"""
import json, math, os, sys, time
import numpy as np, torch
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
ARM = os.environ.get("ARM", "exact"); SEED = int(os.environ.get("SEED", "11")); STEPS = int(os.environ.get("STEPS", "4000")); SMOKE = bool(os.environ.get("SMOKE"))
NB, L = (4, 64) if SMOKE else (8, 512); EVERY = 10 if SMOKE else 250; CKPT_EVERY = 20 if SMOKE else 500
dev = "cuda"; torch.backends.cuda.matmul.allow_tf32 = True
LOG = open(os.path.join(OUT, "log.txt"), "a", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
from transformers import AutoConfig, AutoModelForCausalLM
if SMOKE:
    r = np.random.default_rng(0); TRAIN = torch.from_numpy(np.minimum(r.zipf(1.2, 200000) - 1, 999).astype(np.int64)); VAL = torch.from_numpy(np.minimum(r.zipf(1.2, 20000) - 1, 999).astype(np.int64))
    CFG = "tiny"; cfg = AutoConfig.from_pretrained("EleutherAI/pythia-70m"); cfg.vocab_size = 1000; cfg.num_hidden_layers = 2; cfg.hidden_size = 64; cfg.intermediate_size = 256; cfg.num_attention_heads = 4
else:
    z = np.load("/content/out/wt103_pythia_ids.npz"); TRAIN = torch.from_numpy(z["train"].astype(np.int64)); VAL = torch.from_numpy(z["val"].astype(np.int64))
    CFG = os.environ.get("CFG", "EleutherAI/pythia-1b"); cfg = AutoConfig.from_pretrained(CFG)   # CFG: architecture, e.g. EleutherAI/pythia-410m
gv = torch.Generator().manual_seed(99); val = [torch.stack([VAL[o:o + L] for o in torch.randint(0, len(VAL) - L - 1, (NB,), generator=gv)]).to(dev) for _ in range(4 if SMOKE else 16)]
torch.manual_seed(0); model = AutoModelForCausalLM.from_config(cfg).float().to(dev); model.train()
ps = [p for p in model.parameters() if p.requires_grad]; n = sum(p.numel() for p in ps)
if os.environ.get("ARM", "exact").startswith("D4"):
    try: from torchao.optim import AdamW4bit
    except ImportError: from torchao.prototype.low_bit_optim import AdamW4bit
    opt = AdamW4bit(ps, lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
elif os.environ.get("ARM", "exact").startswith("D8"):
    import bitsandbytes as bnb; opt = bnb.optim.AdamW8bit(ps, lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
else: opt = torch.optim.AdamW(ps, lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
def factored_(v):
    r = v.mean(dim=1, keepdim=True); c = v.mean(dim=0, keepdim=True); v.copy_(r * c / v.mean().clamp_min(1e-38))
def rc_(v, bits=3, step=1.0):                      # row x column times a small per-weight correction, sums repaired
    r = v.mean(dim=1, keepdim=True); c = v.mean(dim=0, keepdim=True); vh = (r * c / v.mean().clamp_min(1e-38)).clamp_min(1e-38)
    e = torch.round(torch.log2(v.clamp_min(1e-38) / vh) / step).clamp_(-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
    out = vh * torch.pow(2.0, e * step); out[v == 0] = 0
    out *= v.sum(dim=1, keepdim=True) / out.sum(dim=1, keepdim=True).clamp_min(1e-38); out *= v.sum(dim=0, keepdim=True) / out.sum(dim=0, keepdim=True).clamp_min(1e-38)
    v.copy_(out)
def quant8_(m, gen, B=256):                         # int8 per 256 values of a row, scale = max |m| / 127, random rounding
    x = m.reshape(-1, m.shape[-1]) if m.dim() >= 2 else m.reshape(1, -1); R, C = x.shape; pad = (-C) % B
    xp = torch.nn.functional.pad(x, (0, pad)).view(R, -1, B); sc = xp.abs().amax(dim=2, keepdim=True) / 127. + 1e-30
    q = torch.floor(xp / sc + torch.rand(xp.shape, generator=gen, device=m.device)).clamp_(-127, 127)
    x.copy_((q * sc).view(R, -1)[:, :C])
def cut_bits(t, k, gen):
    sh = 23 - k; bits = t.view(torch.int32)
    bits.add_(torch.randint(0, 1 << sh, bits.shape, generator=gen, dtype=torch.int32, device=t.device)); bits.bitwise_and_(~((1 << sh) - 1))
def row_fixed_(p, bits, gen):
    m = p if p.dim() == 2 else p.view(1, -1)
    mx = m.abs().amax(dim=1, keepdim=True); q = torch.pow(2.0, torch.ceil(torch.log2(mx.clamp_min(1e-30))) - (bits - 1)); r = m / q; fl = torch.floor(r)
    fl.add_((torch.rand(r.shape, generator=gen, device=p.device) < (r - fl)).to(r.dtype)).clamp_(-(2 ** (bits - 1)) + 1, 2 ** (bits - 1) - 1); m.copy_(fl * q)
# Which parts of the state are cut: W = weights 12 bit per row (random rounding), M = m to 8 mantissa bits (random),
# Q = m in int8 per 256, V = v as row x column, R = v as row x column x 3-bit correction. W12 / M8 / VF = one part alone.
FL = dict(exact="", T12m8="WMV", T12q8="WQV", T12m8rc="WMR", W12="W", M8="M", VF="V", VR="R", VE8="E", VE11="E", VE12="E", T12m8e8="WME", T12m8e12="WME", D8="", D8b16="B", D8b16s="S", D8w12="W", D8w10="W", D8w8="W", D4b16s="S", T12b8e12="WDE")[ARM]   # D = m in bnb block-wise dynamic 8 bit (bnb's own functions)   # D8 = bnb 8-bit m, v; B / S = weights to bf16, nearest / random
WB = dict(D8w10=10, D8w8=8).get(ARM, 12)   # bits per weight for the W arms
VMB = dict(VE11=3, VE12=4, T12m8e12=4, T12b8e12=4).get(ARM, 0)   # mantissa bits kept in v for the E arms (0 = exponent only)   # E = v kept as its exponent only (8 bits per weight), random rounding inside the binade
GPU = torch.cuda.get_device_name(0); GPU_GB = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
ACC = int(os.environ.get("ACC", "2" if GPU_GB < 30 else "1"))   # micro-batches per step (same tokens per step)
SCHED = os.environ.get("SCHED", "const"); TAG = ARM + ("" if SCHED == "const" else "@" + SCHED) + ("" if SMOKE or CFG.endswith("pythia-1b") else "@" + CFG.split("-")[-1])   # TAG names the run in every output
def lr_at(s):
    w = min(1.0, (s + 1) / (5 if SMOKE else 200)); W0 = 5 if SMOKE else 200
    if SCHED == "cos" and s >= W0: return 3e-4 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - W0) / max(1, STEPS - W0)))))
    return 3e-4 * w
STAT_STEPS = {100, 1000, 2000, 3900, 3990}; NAMES = [nm for nm, p in model.named_parameters() if p.requires_grad]
def update_stats(s, w0):                            # size of the Adam update against the 12-bit grid cell, before rounding
    acc = {}
    with torch.no_grad():
        for i, (nm, p, a) in enumerate(zip(NAMES, ps, w0)):
            m = p if p.dim() == 2 else p.view(1, -1); mx = a.view(m.shape).abs().amax(dim=1, keepdim=True)
            q = (torch.pow(2.0, torch.floor(torch.log2(a.view(m.shape).abs().clamp_min(1e-30))) - 7) if ("B" in FL or "S" in FL)
                 else torch.pow(2.0, torch.ceil(torch.log2(mx.clamp_min(1e-30))) - (WB - 1))); r = ((m - a.view(m.shape)).abs() / q).reshape(-1)[::97]
            kd = "emb" if "embed" in nm else ("mat" if p.dim() == 2 else "vec"); acc.setdefault(kd, []).append(r.float().cpu())
            if W_INIT is not None:                  # the w = w0 + d idea: grid of d (= w - init) instead of w, same 12 bits per row
                d = (a - W_INIT[i]).view(m.shape)
                md = d.abs().amax(dim=1, keepdim=True); qd = torch.pow(2.0, torch.ceil(torch.log2(md.clamp_min(1e-30))) - 11)
                acc.setdefault(kd + "_gain", []).append(torch.log2(mx.clamp_min(1e-30) / md.clamp_min(1e-30)).reshape(-1).float().cpu())
                acc.setdefault(kd + "_dcell", []).append(((m - a.view(m.shape)).abs() / qd).reshape(-1)[::97].float().cpu())
    say("   stats step %d lr %.2e" % (s, lr_at(s)))
    for k, v in sorted(acc.items()):
        if k.endswith("_gain") or k.endswith("_dcell"): continue
        v = torch.cat(v); say("   stats step %d %s: update / grid cell median %.3f, share < 0.5 cell %.1f%%, share < 0.05 cell %.1f%% (%d sampled)" % (
            s, k, float(v.median()), 100 * float((v < 0.5).float().mean()), 100 * float((v < 0.05).float().mean()), v.numel()))
        if k + "_gain" in acc:
            gn = torch.cat(acc[k + "_gain"]); dc = torch.cat(acc[k + "_dcell"])
            say("   stats step %d %s w0+d: bits gained log2(rowmax|w| / rowmax|d|) median %.2f, 10th pct %.2f (%d rows) | on the d grid: update median %.3f cells, share < 0.5 cell %.1f%%" % (
                s, k, float(gn.median()), float(gn.quantile(0.1)) if gn.numel() < 16_000_000 else float(gn.sort().values[gn.numel() // 10]), gn.numel(), float(dc.median()), 100 * float((dc < 0.5).float().mean())))
W_INIT = [p.detach().clone() for p in ps] if ("W" in FL and not os.environ.get("NO_W0D")) else None   # the initial weights (seed 0), only for the w0+d statistics
ck = "/content/ck_%s_%d.pt" % (TAG, SEED); start = 0; g = torch.Generator().manual_seed(SEED); gr = torch.Generator(device=dev).manual_seed(1000 + SEED)
if os.path.exists(ck):
    c = torch.load(ck, weights_only=False); model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); g.set_state(c["g"]); gr.set_state(c["gr"]); start = c["step"]; say("resumed %s %d at step %d" % (ARM, SEED, start))
else: say("\n==== %s seed %d: %s architecture, %.0f M weights, %d x %d tokens, %d steps, %d micro-batches | %s" % (TAG, SEED, "tiny" if SMOKE else CFG, n / 1e6, NB, L, STEPS, ACC, GPU))
def held():
    model.eval()
    with torch.no_grad(): v = float(np.mean([float(model(x, labels=x).loss) for x in val]))
    model.train(); return v
t0 = time.time(); torch.cuda.reset_peak_memory_stats(); curve = {}
for s in range(start, STEPS + 1):
    if s % EVERY == 0 or s == STEPS:
        h = held(); curve[s] = h
        with open(os.path.join(OUT, "curve.jsonl"), "a", encoding="utf-8") as f: f.write(json.dumps(dict(arm=TAG, seed=SEED, step=s, held_out=h, t=round(time.time() - t0), gpu=GPU, acc=ACC)) + "\n")
        if not math.isfinite(h): say("   loss is not finite at step %d - stopped" % s); break
    if s == STEPS: break
    if s % CKPT_EVERY == 0 and s > start:
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), g=g.get_state(), gr=gr.get_state(), step=s), ck + ".tmp"); os.replace(ck + ".tmp", ck)
    for gp in opt.param_groups:                        # torchao keeps lr as a tensor: fill it in place
        if torch.is_tensor(gp["lr"]): gp["lr"].fill_(lr_at(s))
        else: gp["lr"] = lr_at(s)
    off = torch.randint(0, len(TRAIN) - L - 1, (NB,), generator=g); x = torch.stack([TRAIN[o:o + L] for o in off]).to(dev)
    for xc in x.chunk(ACC): (model(xc, labels=xc).loss / ACC).backward()
    torch.nn.utils.clip_grad_norm_(ps, 1.0)
    w0 = [p.detach().clone() for p in ps] if (s in STAT_STEPS and any(c in FL for c in "WBS")) else None
    opt.step(); opt.zero_grad(set_to_none=True)
    if w0 is not None: update_stats(s, w0); del w0
    if FL:
        with torch.no_grad():
            if "W" in FL:
                for p in ps: row_fixed_(p.data, WB, gr)
            if "B" in FL:
                for p in ps: p.data.copy_(p.data.to(torch.bfloat16).float())
            if "S" in FL:
                for p in ps: cut_bits(p.data, 7, gr)
            for st in (opt.state.values() if any(c in FL for c in "MQVRED") else []):
                if "D" in FL:
                    import bitsandbytes.functional as BF; m_ = st["exp_avg"]; q_, qs_ = BF.quantize_blockwise(m_, blocksize=256); m_.copy_(BF.dequantize_blockwise(q_, qs_))
                if st["exp_avg_sq"].dim() == 2 and ("V" in FL or "R" in FL): (rc_ if "R" in FL else factored_)(st["exp_avg_sq"])
                if "E" in FL: cut_bits(st["exp_avg_sq"], VMB, gr)
                if "Q" in FL: quant8_(st["exp_avg"], gr)
                elif "M" in FL: cut_bits(st["exp_avg"], 8, gr)
rec = dict(exp="big_scratch", arm=TAG, sched=SCHED, gpu=GPU, acc=ACC, seed=SEED, steps=STEPS, curve=curve, seconds_this_process=round(time.time() - t0), peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), n=n, resumed_from=start)
with open(os.path.join(OUT, "results.jsonl"), "a", encoding="utf-8") as f: f.write(json.dumps(rec) + "\n")
say("   %s seed %d done: %s | peak %.1f GB | %.0f s" % (TAG, SEED, "  ".join("%d:%.4f" % (k, v) for k, v in sorted(curve.items()) if k % (EVERY * 4) == 0 or k == STEPS), rec["peak_gb"], time.time() - t0))
if os.path.exists(ck): os.remove(ck)
