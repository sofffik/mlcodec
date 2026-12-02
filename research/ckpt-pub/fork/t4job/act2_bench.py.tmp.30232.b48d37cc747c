"""Where can lossless activation coding improve? (PREDICTION_act2.md). Same models and text as act_bench.py.
Structure our coder does not use today: CHANNEL (per-channel scale), TOKEN (same channel, previous token) and LAYER
(the residual stream x_{l+1} = x_l + update, stored at every layer by activation checkpointing).
Per type (one middle layer): ours token-major vs channel-major; H(exponent), H(exponent | channel), H(exponent | same
channel previous token) (plug-in estimates on the 8-bit exponent: <= 256 symbols per context, >= 2048 samples per
context, bias < 0.02 bits). Residual stream at EVERY layer (+ the final norm's input): ours per layer plain, ours on the
exact difference of ordered bf16 patterns to the previous layer, ours on XOR with the previous layer, round trips
checked; entropy of the 16-bit difference vs the value.
usage: act2_bench.py OUT     (SMOKE=1: two tiny random models, CPU)"""
import os, sys, time
import numpy as np, torch
import mlcodec
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); SMOKE = os.environ.get("SMOKE") == "1"
RES = os.path.join(OUT, "act2_results.txt")
def say(s): print(s, flush=True); open(RES, "a").write(s + "\n")
dev = "cuda" if torch.cuda.is_available() else "cpu"
S = 64 if SMOKE else 8192
def models():
    if SMOKE:
        from transformers import LlamaConfig, LlamaForCausalLM, PhiConfig, PhiForCausalLM
        torch.manual_seed(0)
        a = LlamaForCausalLM(LlamaConfig(vocab_size=500, hidden_size=64, intermediate_size=160, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128))
        b = PhiForCausalLM(PhiConfig(vocab_size=500, hidden_size=64, intermediate_size=160, num_hidden_layers=4, num_attention_heads=4, max_position_embeddings=128))
        return [("tiny-llama", a, None), ("tiny-phi", b, None)]
    from transformers import AutoTokenizer
    big = torch.cuda.get_device_properties(0).total_memory > 20e9 if dev == "cuda" else False
    return [(r, r, AutoTokenizer.from_pretrained(r)) for r in ("Qwen/Qwen2.5-7B" if big else "Qwen/Qwen2.5-3B", "microsoft/phi-2")]
def text_ids(tok, n):
    if tok is None: return torch.randint(0, 500, (1, n))
    from datasets import load_dataset
    t = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")["text"])
    ids = tok(t[:400_000], return_tensors="pt")["input_ids"][:, :n]; assert ids.shape[1] == n; return ids
def find(m, *names):
    for n in names:
        x = m
        for part in n.split("."):
            x = getattr(x, part, None)
            if x is None: break
        if x is not None: return x
    return None
def bits_of(t): return t.detach().to(torch.bfloat16).reshape(-1, t.shape[-1]).contiguous().view(torch.int16).cpu().numpy().copy()
def H(sym, k):
    c = np.bincount(sym.reshape(-1).astype(np.int64), minlength=k).astype(np.float64); p = c[c > 0] / c.sum(); return float(-(p * np.log2(p)).sum())
def Hcond(sym, ctx, k):
    """H(sym | ctx) = H(ctx, sym) - H(ctx)"""
    ctx = ctx.reshape(-1).astype(np.int64); sym = sym.reshape(-1).astype(np.int64)
    return H(ctx * k + sym, int(ctx.max() + 1) * k) - H(ctx, int(ctx.max() + 1))
def ordered(a16):
    """sign-magnitude bf16 pattern -> monotone 16-bit integer (an involution: applying it twice gives the pattern back)"""
    u = a16.view(np.uint16).astype(np.int32); return (u ^ (((u >> 15) & 1) * 0x7FFF)).astype(np.uint16).view(np.int16)
def size(a16):
    c = mlcodec.compress(mlcodec.as_bf16(np.ascontiguousarray(a16)), level=1, threads=os.cpu_count())
    d = mlcodec.decompress(c, "bfloat16", a16.shape, threads=os.cpu_count())
    d = d.view(torch.int16).numpy() if torch.is_tensor(d) else np.asarray(d).view(np.int16)
    assert np.array_equal(d, a16), "round trip failed"
    return len(c)
say("=== %s | %s | torch %s | s = %d" % (time.strftime("%Y-%m-%d %H:%M"), torch.cuda.get_device_name(0) if dev == "cuda" else "CPU", torch.__version__, S))
for label, src, tok in models():
    if isinstance(src, str):
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
    else: model = src.to(torch.bfloat16).to(dev).eval()
    layers = model.model.layers; L = len(layers); mid = L // 2
    resid = {i: [] for i in range(L + 1)}; cap = {t: [] for t in ("qkv_in", "ln2_in", "act_in", "down_in")}; hooks = []
    for i, ly in enumerate(layers):
        hooks.append(find(ly, "input_layernorm").register_forward_pre_hook(lambda m, a, i=i: resid[i].append(bits_of(a[0]))))
    fin = find(model.model, "norm", "final_layernorm")
    hooks.append(fin.register_forward_pre_hook(lambda m, a: resid[L].append(bits_of(a[0]))))
    ly = layers[mid]
    hooks.append(find(ly, "input_layernorm").register_forward_hook(lambda m, a, o: cap["qkv_in"].append(bits_of(o))))
    n2 = find(ly, "post_attention_layernorm")
    if n2 is not None: hooks.append(n2.register_forward_pre_hook(lambda m, a: cap["ln2_in"].append(bits_of(a[0]))))
    hooks.append(find(ly, "mlp.act_fn", "mlp.activation_fn").register_forward_hook(lambda m, a, o: cap["act_in"].append(bits_of(a[0]))))
    hooks.append(find(ly, "mlp.down_proj", "mlp.fc2").register_forward_pre_hook(lambda m, a: cap["down_in"].append(bits_of(a[0]))))
    s_m = min(S, getattr(model.config, "max_position_embeddings", S) or S); ids = text_ids(tok, S)[:, :s_m].to(dev)
    CH = 16 if SMOKE else 1024; past = None                      # chunked prefill, no lm_head (as act_bench.py)
    with torch.no_grad():
        for i in range(0, ids.shape[1], CH):
            past = model.model(input_ids=ids[:, i:i + CH], past_key_values=past, use_cache=True).past_key_values
    for h in hooks: h.remove()
    del model, past
    if dev == "cuda": torch.cuda.empty_cache()
    say("--- %s: s = %d, %d layers; types at layer %d; residual stream at all %d layers + final norm input" % (label, s_m, L, mid, L))
    # 1+2: channel and token structure, one middle layer per type
    types = {"ln_in (residual)": np.concatenate(resid[mid])}
    for k, v in cap.items():
        if v: types[k] = np.concatenate(v)
    for name, a in types.items():
        T, C = a.shape; e = ((a.view(np.uint16) >> 7) & 0xFF).astype(np.int64)
        rt = a.size * 2 / size(a); rc = a.size * 2 / size(a.T.copy())
        he = H(e, 256); hc = Hcond(e, np.broadcast_to(np.arange(C), (T, C)), 256); ht = Hcond(e[1:], e[:-1], 256)
        say("   %-17s %5.0f MB | ours token-major %.3fx (%.2f bits), channel-major %.3fx (%.2f bits, %+.1f%%) | H(exp) %.2f, | channel %.2f (-%.2f), | previous token %.2f (-%.2f)" % (
            name, a.size * 2 / 1e6, rt, 16 / rt, rc, 16 / rc, 100 * (rc / rt - 1), he, hc, he - hc, ht, he - ht))
    # 3: layer structure of the residual stream
    raw = plain = dif = xor = 0; hv = []; hd = []; per = []
    for i in range(L + 1):
        x = np.concatenate(resid[i]); resid[i] = x; raw += x.size * 2; sp = size(x); plain += sp
        if i == 0: dif += sp; xor += sp; continue
        prev = resid[i - 1]
        d = (ordered(x).astype(np.int32) - ordered(prev).astype(np.int32)).astype(np.int16)
        back = ordered((ordered(prev).astype(np.int32) + d.astype(np.int32)).astype(np.int16))
        assert np.array_equal(back, x), "layer difference does not undo"
        xr = x ^ prev; assert np.array_equal(xr ^ prev, x)
        sd = size(d); sx = size(xr); dif += sd; xor += sx
        hv.append(H(x.view(np.uint16), 65536)); hd.append(H(d.view(np.uint16), 65536)); per.append((i, x.size * 2 / sp, x.size * 2 / sd))
        resid[i - 1] = None
    step = max(1, len(per) // 6)
    say("   residual stack: per layer (layer: plain -> difference to the previous layer): " + ", ".join("%d: %.2fx -> %.2fx" % p for p in per[::step]) + ", last %d: %.2fx -> %.2fx" % per[-1])
    say("   residual stack, all %d tensors (%.0f MB): ours plain %.3fx | difference to the previous layer %.3fx | XOR with it %.3fx | order-0 entropy, median over layers: value %.2f bits, difference %.2f bits" % (
        L + 1, raw / 1e6, raw / plain, raw / dif, raw / xor, float(np.median(hv)), float(np.median(hd))))
say("ACT2 DONE")
