"""Can a 7B model be FULLY fine-tuned on one home-size card, and does that beat what home users do (LoRA, QLoRA) on the
same card, data, steps and held-out set?
Card size is enforced with torch.cuda.set_per_process_memory_fraction (CAP_GB), so a 40 GB A100 behaves like a 24 GB or
16 GB card for memory (not for speed: the tokens-per-second figures are this card's).
Methods
  full16  all weights trained. Weights stored in bfloat16 and written back with random rounding (no float32 master copy);
          no first moments; second moments as one value per row and one per column (Adafactor's form); the update of
          each tensor is done inside the backward pass the moment its gradient is ready, then the gradient is freed,
          so gradients never exist for the whole model at once (as in LOMO / AdaLomo). No global gradient clipping.
  lora    base weights frozen in bfloat16, LoRA rank 16 on every linear layer, AdamW on the adapters
  qlora   the same with the base weights in 4-bit NF4 (bitsandbytes)
All with activation checkpointing, batch 4 x 512 tokens, 2 data orders. Data: databricks-dolly-15k (CC BY-SA 3.0),
last 500 examples held out. Every finished run goes to OUT/results.jsonl at once.
usage: python ft_home.py OUT  (env: MODEL, CAP_GB, STEPS, METHODS, LR_FULL, LR_LORA, SMOKE)"""
import json, math, os, sys, time, urllib.request
import numpy as np, torch
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
SMOKE = bool(os.environ.get("SMOKE"))
MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-0.5B" if SMOKE else "Qwen/Qwen2.5-7B")
CAP = float(os.environ.get("CAP_GB", "24")); STEPS = int(os.environ.get("STEPS", "20" if SMOKE else "300"))
METHODS = os.environ.get("METHODS", "full16,lora,qlora").split(","); SEEDS = [int(x) for x in os.environ.get("SEEDS", "11,12").split(",")]
LR_FULL = float(os.environ.get("LR_FULL", "1e-5")); LR_LORA = float(os.environ.get("LR_LORA", "2e-4"))
NB, L = 4, 512
dev = "cuda"; total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
torch.cuda.set_per_process_memory_fraction(min(1.0, CAP / total))
LOG = open(os.path.join(OUT, "log.txt"), "a", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
say("\n==== start %s | %s %.0f GB, capped at %.0f GB | model %s | torch %s" % (time.strftime("%Y-%m-%d %H:%M"), torch.cuda.get_device_name(0), total, CAP, MODEL, torch.__version__))
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(MODEL)

# ---------------- data: dolly-15k, examples split before packing
path = "/content/dolly.jsonl"
if not os.path.exists(path): urllib.request.urlretrieve("https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl", path)
rows = [json.loads(l) for l in open(path, encoding="utf-8")]
def fmt(r): return "### Instruction:\n%s\n\n%s### Response:\n%s" % (r["instruction"], ("### Context:\n%s\n\n" % r["context"]) if r.get("context") else "", r["response"])
def pack(rs):
    ids = []
    for r in rs: ids += tok(fmt(r), add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    n = len(ids) // L; return torch.tensor(ids[:n * L]).view(n, L)
TRAIN, VAL = pack(rows[:-500]), pack(rows[-500:])[: (8 if SMOKE else 32)]
say("dolly-15k: %d training sequences of %d tokens, %d held-out sequences" % (len(TRAIN), L, len(VAL)))

def held_out(model):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(VAL), NB): out.append(float(model(VAL[i:i + NB].to(dev), labels=VAL[i:i + NB].to(dev)).loss))
    model.train(); return float(np.mean(out))

# ---------------- full16: the update inside backward
def attach_full16(model, lr, b2=0.999, eps=1e-8, seed=0):
    gen = torch.Generator(device=dev).manual_seed(seed); n_state = 0
    for p in model.parameters():
        if not p.requires_grad: continue
        st = {"t": 0}
        if p.dim() == 2: st["r"] = torch.zeros(p.shape[0], 1, device=dev); st["c"] = torch.zeros(1, p.shape[1], device=dev); n_state += p.shape[0] + p.shape[1]
        else: st["v"] = torch.zeros(p.shape, device=dev); n_state += p.numel()
        def hook(param, st=st):
            g = param.grad; st["t"] += 1; bc = 1 - b2 ** st["t"]
            with torch.no_grad():
                if param.dim() == 2:
                    rows_, cols = param.shape; step = max(1, (1 << 24) // cols); colsum = torch.zeros(1, cols, device=dev)
                    for i in range(0, rows_, step):
                        g2 = g[i:i + step].float().pow_(2)
                        st["r"][i:i + step].mul_(b2).add_(g2.mean(dim=1, keepdim=True), alpha=1 - b2); colsum += g2.sum(dim=0, keepdim=True); del g2
                    st["c"].mul_(b2).add_(colsum / rows_, alpha=1 - b2); rmean = st["r"].mean().clamp_min(1e-30)
                    for i in range(0, rows_, step):
                        vh = st["r"][i:i + step] * st["c"] / rmean / bc
                        new = param[i:i + step].float() - lr * g[i:i + step].float() / (vh.sqrt_() + eps)
                        bits = new.view(torch.int32); bits.add_(torch.randint(0, 1 << 16, bits.shape, device=dev, dtype=torch.int32, generator=gen)); bits.bitwise_and_(-65536)
                        param[i:i + step].copy_(new.to(param.dtype)); del new, vh
                else:
                    gf = g.float(); st["v"].mul_(b2).add_(gf * gf, alpha=1 - b2)
                    new = param.float() - lr * gf / ((st["v"] / bc).sqrt() + eps)
                    if param.dtype == torch.bfloat16:
                        bits = new.view(torch.int32); bits.add_(torch.randint(0, 1 << 16, bits.shape, device=dev, dtype=torch.int32, generator=gen)); bits.bitwise_and_(-65536)
                    param.copy_(new.to(param.dtype))
            param.grad = None
        p.register_post_accumulate_grad_hook(hook)
    return n_state

def build(method, seed):
    torch.manual_seed(seed)
    if method == "full16":
        m = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(dev)
        m.gradient_checkpointing_enable(); m.config.use_cache = False
        n_state = attach_full16(m, LR_FULL, seed=seed); return m, None, "state %.1f M numbers (%.4f per weight)" % (n_state / 1e6, n_state / sum(p.numel() for p in m.parameters()))
    from peft import LoraConfig, get_peft_model
    if method == "lora":
        m = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(dev); m.gradient_checkpointing_enable(); m.enable_input_require_grads()
    else:
        from transformers import BitsAndBytesConfig
        from peft import prepare_model_for_kbit_training
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        m = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=q, device_map={"": 0}); m = prepare_model_for_kbit_training(m, use_gradient_checkpointing=True)
    m.config.use_cache = False
    m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM"))
    tr = [p for p in m.parameters() if p.requires_grad]
    return m, torch.optim.AdamW(tr, lr=LR_LORA, weight_decay=0.0), "%.1f M trainable weights" % (sum(p.numel() for p in tr) / 1e6)

evals = sorted({0, STEPS // 6, STEPS // 3, 2 * STEPS // 3, STEPS})
for seed in SEEDS:
    for method in METHODS:
        rec = dict(method=method, seed=seed, model=MODEL, cap_gb=CAP, steps=STEPS, gpu=torch.cuda.get_device_name(0))
        try:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
            model, opt, info = build(method, seed); model.train(); load_s = time.time() - t0
            g = torch.Generator().manual_seed(seed); held = {}; ttrain = 0.0; tl = []
            for s in range(STEPS + 1):
                if s in evals: held[s] = held_out(model)
                if s == STEPS or not math.isfinite(held.get(s, 0.0)): break
                x = TRAIN[torch.randint(0, len(TRAIN), (NB,), generator=g)].to(dev); t1 = time.time()
                loss = model(x, labels=x).loss; loss.backward()
                if opt is not None: opt.step(); opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize(); ttrain += time.time() - t1; tl.append(float(loss))
            rec.update(ok=True, info=info, held_out=held, train_loss_last20=float(np.mean(tl[-20:])), peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                       tokens_per_s=round(NB * L * len(tl) / ttrain, 1), load_s=round(load_s))
            say("   %-7s data order %d: held-out %s | peak %.1f GB | %.0f tokens/s | %s" % (method, seed, "  ".join("%d:%.4f" % (k, held[k]) for k in sorted(held)), rec["peak_gb"], rec["tokens_per_s"], info))
        except torch.OutOfMemoryError as e:
            rec.update(ok=False, error="out of memory at %.0f GB cap" % CAP, peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)); say("   %-7s data order %d: DOES NOT FIT (%s)" % (method, seed, rec["error"]))
        except Exception as e:
            import traceback; rec.update(ok=False, error=repr(e)[:300]); say("   %-7s data order %d: FAILED %r" % (method, seed, e)); say(traceback.format_exc()[-1200:])
        with open(os.path.join(OUT, "results.jsonl"), "a", encoding="utf-8") as f: f.write(json.dumps(rec) + "\n")
        for v in ("model", "opt"):
            if v in dir(): pass
        model = opt = None; import gc; gc.collect(); torch.cuda.empty_cache()
say("==== all done %s" % time.strftime("%Y-%m-%d %H:%M"))
