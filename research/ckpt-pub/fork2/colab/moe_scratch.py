"""Sofi's '2+3' (2026-11-26): a mixture-of-experts model trained FROM SCRATCH with the compact state, on curated text
(FineWeb-Edu) and on WikiText-103 at equal tokens.
Model: Mixtral-style, 12 layers, width 768, 8 experts per layer of which 2 are used per token, expert width 2048,
Pythia tokenizer -> about 560 M weights in total, about 220 M used per token.
Variants (the state cut after EVERY step, simulated: tensors stay float32, values are rounded)
  exact   AdamW float32
  T12m8   12-bit weights with one exponent per row (random rounding) + first moments kept to 8 mantissa bits (about 16
          bits of storage) + second moments from row x column values. Expert weights stored as 3-D tensors are treated
          as one matrix per expert row block (rows = all but the last dimension).
Training: lr 6e-4, warm-up 100, betas 0.9/0.95, weight decay 0.1, clip 1.0, 16 x 512 tokens, router auxiliary loss 0.01.
Held-out: BOTH held-out sets for every model (WikiText-103 validation and FineWeb-Edu held-out documents), language loss
only (no auxiliary loss). Every finished run goes to OUT/results.jsonl at once.
env: DATA=wiki|edu  VARIANTS  SEEDS  STEPS  SMOKE"""
import json, math, os, sys, time, urllib.request
import numpy as np, torch
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); SMOKE = bool(os.environ.get("SMOKE"))
DATA = os.environ.get("DATA", "wiki"); VARIANTS = os.environ.get("VARIANTS", "exact,T12m8").split(","); SEEDS = [int(x) for x in os.environ.get("SEEDS", "11,12").split(",")]
STEPS = int(os.environ.get("STEPS", "40" if SMOKE else "600")); NB, L = (4, 128) if SMOKE else (16, 512)
dev = "cuda"; torch.backends.cuda.matmul.allow_tf32 = True
LOG = open(os.path.join(OUT, "log.txt"), "a", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
say("\n==== start %s | %s | data %s | variants %s | seeds %s" % (time.strftime("%Y-%m-%d %H:%M"), torch.cuda.get_device_name(0), DATA, VARIANTS, SEEDS))

def edu_ids():
    cache = "/content/out/fineweb_edu_pythia_ids.npz"
    if os.path.exists(cache):
        z = np.load(cache); return z["train"], z["val"]
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m"); path = "/content/fwe.parquet"
    if not os.path.exists(path): urllib.request.urlretrieve("https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/000_00000.parquet", path)
    texts = pq.read_table(path, columns=["text"]).column("text").to_pylist(); va_texts, tr_texts = texts[:2000], texts[2000:]
    def tokenise(ts, limit):
        out = []; n = 0
        for i in range(0, len(ts), 5000):
            for x in tok(ts[i:i + 5000], add_special_tokens=False)["input_ids"]: out.append(np.asarray(x + [tok.eos_token_id], np.int32)); n += len(x) + 1
            if n >= limit: break
        return np.concatenate(out)[:limit]
    tr, va = tokenise(tr_texts, 60_000_000), tokenise(va_texts, 2_000_000); np.savez(cache, train=tr, val=va)
    say("FineWeb-Edu: %.1f M training tokens, %.1f M held-out tokens (first 2000 documents held out)" % (tr.size / 1e6, va.size / 1e6)); return tr, va
if SMOKE:
    r = np.random.default_rng(0); wiki = (np.minimum(r.zipf(1.2, 300000) - 1, 1999), np.minimum(r.zipf(1.2, 30000) - 1, 1999)); edu = (np.minimum(r.zipf(1.3, 300000) - 1, 1999), np.minimum(r.zipf(1.3, 30000) - 1, 1999))
else:
    if not os.path.exists("/content/out/wt103_pythia_ids.npz"):            # a fresh machine: tokenise WikiText-103 once, as lossy_gpu*.py does
        import pyarrow.parquet as pq
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m"); base = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/"; os.makedirs("/content/out", exist_ok=True)
        def get(name, limit):
            path = "/content/" + name
            if not os.path.exists(path): urllib.request.urlretrieve(base + name, path)
            texts = [t for t in pq.read_table(path, columns=["text"]).column("text").to_pylist() if t and t.strip()]; out = []; n = 0
            for i in range(0, len(texts), 20000):
                for x in tok(texts[i:i + 20000], add_special_tokens=False)["input_ids"]: out.append(np.asarray(x, np.int32)); n += len(x)
                if n >= limit: break
            return np.concatenate(out)[:limit]
        np.savez("/content/out/wt103_pythia_ids.npz", train=get("train-00000-of-00002.parquet", 60_000_000), val=get("validation-00000-of-00001.parquet", 2_000_000))
        say("WikiText-103 tokenised on this machine")
    z = np.load("/content/out/wt103_pythia_ids.npz"); wiki = (z["train"], z["val"]); edu = edu_ids()
TRAIN = torch.from_numpy((wiki if DATA == "wiki" else edu)[0].astype(np.int64))
gv = torch.Generator().manual_seed(99)
def held(arr, n):
    a = torch.from_numpy(arr.astype(np.int64)); return [torch.stack([a[o:o + L] for o in torch.randint(0, len(a) - L - 1, (NB,), generator=gv)]).to(dev) for _ in range(n)]
VALS = {"wiki": held(wiki[1], 4 if SMOKE else 16), "edu": held(edu[1], 4 if SMOKE else 16)}

def make_model():
    from transformers import MixtralConfig, MixtralForCausalLM
    if SMOKE: cfg = MixtralConfig(vocab_size=2000, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4, num_local_experts=4, num_experts_per_tok=2, max_position_embeddings=L, router_aux_loss_coef=0.01, output_router_logits=True, tie_word_embeddings=False)
    else: cfg = MixtralConfig(vocab_size=50304, hidden_size=768, intermediate_size=2048, num_hidden_layers=12, num_attention_heads=12, num_key_value_heads=12, num_local_experts=8, num_experts_per_tok=2, max_position_embeddings=1024, router_aux_loss_coef=0.01, output_router_logits=True, tie_word_embeddings=False)
    torch.manual_seed(0); return MixtralForCausalLM(cfg).float()
def as2d(t): return t.reshape(-1, t.shape[-1]) if t.dim() >= 2 else None
def factored_(v):
    m = as2d(v); r = m.mean(dim=1, keepdim=True); c = m.mean(dim=0, keepdim=True); m.copy_(r * c / m.mean().clamp_min(1e-38))
def cut_bits(t, k, gen):
    sh = 23 - k; bits = t.view(torch.int32)
    bits.add_(torch.randint(0, 1 << sh, bits.shape, generator=gen, dtype=torch.int32, device=t.device)); bits.bitwise_and_(~((1 << sh) - 1))
def row_fixed_(p, bits, gen):
    m = as2d(p) if p.dim() >= 2 else p.view(1, -1)
    mx = m.abs().amax(dim=1, keepdim=True); q = torch.pow(2.0, torch.ceil(torch.log2(mx.clamp_min(1e-30))) - (bits - 1)); r = m / q; fl = torch.floor(r)
    fl.add_((torch.rand(r.shape, generator=gen, device=p.device) < (r - fl)).to(r.dtype)).clamp_(-(2 ** (bits - 1)) + 1, 2 ** (bits - 1) - 1); m.copy_(fl * q)
def evaluate(model):
    model.eval(); out = {}
    with torch.no_grad():
        for k, val in VALS.items(): out[k] = float(np.mean([float(model(x, labels=x, output_router_logits=False).loss) for x in val]))
    model.train(); return out

model = make_model().to(dev); W0 = {k: v.detach().clone() for k, v in model.state_dict().items()}
if os.environ.get("GC"): model.gradient_checkpointing_enable(); model.config.use_cache = False   # recompute activations in backward: same numbers, less memory (L4)
n_all = sum(p.numel() for p in model.parameters()); n_exp = sum(p.numel() for n, p in model.named_parameters() if "experts" in n)
cfg = model.config; n_active = n_all - n_exp + n_exp * cfg.num_experts_per_tok / cfg.num_local_experts
say("model: %.0f M weights in total, %.0f M in experts, about %.0f M used per token; %d x %d tokens per step, %d steps" % (n_all / 1e6, n_exp / 1e6, n_active / 1e6, NB, L, STEPS))
evals = sorted({0, STEPS // 6, STEPS // 3, 2 * STEPS // 3, STEPS})
for seed in SEEDS:
    for v in VARIANTS:
        model.load_state_dict(W0); ps = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(ps, lr=6e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
        g = torch.Generator().manual_seed(seed); gr = torch.Generator(device=dev).manual_seed(1000 + seed); out = {}; tl = []; t0 = time.time(); torch.cuda.reset_peak_memory_stats()
        for s in range(STEPS + 1):
            if s in evals:
                out[s] = evaluate(model)
                if not all(math.isfinite(x) for x in out[s].values()): break
            if s == STEPS: break
            for gp in opt.param_groups: gp["lr"] = 6e-4 * min(1.0, (s + 1) / (5 if SMOKE else 100))
            off = torch.randint(0, len(TRAIN) - L - 1, (NB,), generator=g); x = torch.stack([TRAIN[o:o + L] for o in off]).to(dev)
            loss = model(x, labels=x).loss; loss.backward(); torch.nn.utils.clip_grad_norm_(ps, 1.0); opt.step(); opt.zero_grad(set_to_none=True); tl.append(float(loss))
            if v == "T12m8":
                with torch.no_grad():
                    for p in ps: row_fixed_(p.data, 12, gr)
                    for st in opt.state.values():
                        if st["exp_avg_sq"].dim() >= 2: factored_(st["exp_avg_sq"])
                        cut_bits(st["exp_avg"], 8, gr)
        rec = dict(exp="moe_scratch", data=DATA, variant=v, seed=seed, steps=STEPS, held_out=out, seconds=round(time.time() - t0), peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                   n_total=n_all, n_active=round(n_active), gpu=torch.cuda.get_device_name(0))
        with open(os.path.join(OUT, "results.jsonl"), "a", encoding="utf-8") as f: f.write(json.dumps(rec) + "\n")
        say("   %-6s data %s order %d: %s  (%.0f s)" % (v, DATA, seed, "  ".join("%d: wiki %.4f edu %.4f" % (k, out[k]["wiki"], out[k]["edu"]) for k in sorted(out)), time.time() - t0))
say("==== all done %s" % time.strftime("%Y-%m-%d %H:%M"))
