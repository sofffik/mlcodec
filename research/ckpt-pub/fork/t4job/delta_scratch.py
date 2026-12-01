"""Item 1: lossy delta checkpoints FROM SCRATCH (fine-tunes were measured before; pretraining never).
Pythia-160m architecture trained from scratch on WikiText-103 (lr 6e-4, warm-up 100, betas 0.9/0.95, wd 0.1, clip 1.0,
8 x 512 tokens, fp16 autocast + GradScaler on a T4, the same for every variant). Every K steps a checkpoint is written as a
CLOSED-LOOP rounded change of the weights (saved = prev_saved + q * round((w - prev_saved) / q)) and training RESUMES from
the saved state (the worst case: every checkpoint is restored). Variants:
  exact          q = 0 (the reference)
  q1e-4..q3e-3   weights rounded as above, optimizer state exact
  pkg1e-3        weights at q = 1e-3 + first moments rounded to bfloat16 + second moments as row x column (Adafactor form)
Per checkpoint: bits per weight of the rounded change (entropy of the integers, per tensor), and held-out loss.
Two data orders; differences are paired per order. Results appended to OUT/item1.jsonl after each run.
usage: delta_scratch.py OUT [steps] [K]       (SMOKE=1: tiny model, random tokens, CPU)"""
import json, math, os, sys, time
import numpy as np, torch
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); SMOKE = bool(os.environ.get("SMOKE"))
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else (30 if SMOKE else 500)
K = int(sys.argv[3]) if len(sys.argv) > 3 else (10 if SMOKE else 100)
dev = "cuda" if torch.cuda.is_available() else "cpu"
LOG = open(os.path.join(OUT, "item1_log.txt"), "a", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
B, T = (4, 32) if SMOKE else (8, 512)
def load_ids():
    if SMOKE:
        r = np.random.default_rng(0)
        return (torch.from_numpy(np.minimum(r.zipf(1.2, 200000) - 1, 999).astype(np.int64)),
                torch.from_numpy(np.minimum(r.zipf(1.2, 40000) - 1, 999).astype(np.int64)))
    import pyarrow.parquet as pq, urllib.request
    from transformers import AutoTokenizer
    cache = os.path.join(OUT, "wt103_pythia_ids.npz")
    if os.path.exists(cache):
        z = np.load(cache); return torch.from_numpy(z["train"].astype(np.int64)), torch.from_numpy(z["val"].astype(np.int64))
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
    base = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/"
    def get(name, limit):
        path = os.path.join("/content" if os.path.isdir("/content") else OUT, name)
        if not os.path.exists(path): urllib.request.urlretrieve(base + name, path)
        texts = [t for t in pq.read_table(path, columns=["text"]).column("text").to_pylist() if t and t.strip()]; out, n = [], 0
        for i in range(0, len(texts), 20000):
            for x in tok(texts[i:i + 20000], add_special_tokens=False)["input_ids"]: out.append(np.asarray(x, np.int32)); n += len(x)
            if n >= limit: break
        return np.concatenate(out)[:limit]
    tr = get("train-00000-of-00002.parquet", 30_000_000); va = get("validation-00000-of-00001.parquet", 1_000_000)
    np.savez(cache, train=tr, val=va); return torch.from_numpy(tr.astype(np.int64)), torch.from_numpy(va.astype(np.int64))
TRAIN, VAL = load_ids()
def make_model():
    torch.manual_seed(0)
    if SMOKE:
        class M(torch.nn.Module):
            def __init__(s):
                super().__init__(); s.e = torch.nn.Embedding(1000, 32); s.h = torch.nn.Linear(32, 32); s.o = torch.nn.Linear(32, 1000)
            def forward(s, x, labels=None):
                lg = s.o(torch.tanh(s.h(s.e(x)))); r = type("R", (), {})()
                r.loss = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, 1000).float(), labels[:, 1:].reshape(-1)); return r
        return M().to(dev)
    from transformers import AutoConfig, AutoModelForCausalLM
    return AutoModelForCausalLM.from_config(AutoConfig.from_pretrained("EleutherAI/pythia-160m")).float().to(dev)
VAL_BATCHES = 4 if SMOKE else 40
def held_out(m):
    m.eval(); g = torch.Generator().manual_seed(1234); tot = 0.0
    with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda")):
        for _ in range(VAL_BATCHES):
            st = torch.randint(0, VAL.numel() - T - 1, (B,), generator=g); x = torch.stack([VAL[s:s + T] for s in st]).to(dev)
            tot += float(m(x, labels=x).loss)
    m.train(); return tot / VAL_BATCHES
def entropy_bits(k):
    """bits per value of an integer tensor by its own histogram (what an entropy coder would pay, table cost aside)"""
    _, c = torch.unique(k, return_counts=True); p = c.double() / k.numel(); return float(-(p * torch.log2(p)).sum())
def factored(v):
    if v.dim() < 2: return v
    v2 = v.reshape(v.shape[0], -1); r = v2.mean(1, keepdim=True); c = v2.mean(0, keepdim=True)
    return (r * c / v2.mean().clamp_min(1e-38)).reshape(v.shape)
def run(variant, q, order):
    model = make_model(); params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100))
    scaler = torch.amp.GradScaler(enabled=(dev == "cuda"))
    saved = [p.detach().clone() for p in params]                    # the last SAVED (restored) weights: the closed loop
    g = torch.Generator().manual_seed(100 + order); curve = []; bits = []
    for step in range(1, STEPS + 1):
        st = torch.randint(0, TRAIN.numel() - T - 1, (B,), generator=g); x = torch.stack([TRAIN[s:s + T] for s in st]).to(dev)
        with torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda")):
            loss = model(x, labels=x).loss
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); sched.step()
        if step % K == 0:
            if q > 0:
                nb = 0.0; nw = 0
                with torch.no_grad():
                    for p, s in zip(params, saved):
                        kq = torch.round((p - s) / q); s.add_(kq * q); p.copy_(s)        # save the rounded change, resume from it
                        nb += entropy_bits(kq.to(torch.int64)) * p.numel(); nw += p.numel()
                        if variant.startswith("pkg"):
                            stt = opt.state[p]
                            stt["exp_avg"].copy_(stt["exp_avg"].to(torch.bfloat16).float())
                            stt["exp_avg_sq"].copy_(factored(stt["exp_avg_sq"]))
                bits.append(nb / nw)
            curve.append((step, held_out(model)))
    return curve, bits
VARIANTS = [("exact", 0.0), ("q1e-4", 1e-4), ("q3e-4", 3e-4), ("q1e-3", 1e-3), ("q3e-3", 3e-3), ("pkg1e-3", 1e-3)]
say("==== %s | %s | torch %s | %d steps, checkpoint every %d, %dx%d tokens" % (time.strftime("%Y-%m-%d %H:%M"),
    torch.cuda.get_device_name(0) if dev == "cuda" else "CPU", torch.__version__, STEPS, K, B, T))
res = {}
for order in (0, 1):
    for name, q in VARIANTS:
        t0 = time.time(); curve, bits = run(name, q, order); res[(name, order)] = curve
        rec = {"variant": name, "q": q, "order": order, "curve": curve, "bits": bits, "sec": time.time() - t0}
        open(os.path.join(OUT, "item1.jsonl"), "a").write(json.dumps(rec) + "\n")
        say("  order %d %-8s final held-out %.4f | bits/weight per change %s | %.0f s" % (order, name, curve[-1][1],
            " ".join("%.2f" % b for b in bits) if bits else "-", time.time() - t0))
say("\npaired gap to exact at the end (order 0 / order 1), and the exact runs' own spread between orders:")
spread = abs(res[("exact", 0)][-1][1] - res[("exact", 1)][-1][1])
for name, q in VARIANTS[1:]:
    d = [res[(name, o)][-1][1] - res[("exact", o)][-1][1] for o in (0, 1)]
    say("  %-8s %+.4f / %+.4f   (exact order spread %.4f)" % (name, d[0], d[1], spread))
say("ITEM1 DONE")
