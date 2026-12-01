"""Lossless compression of forward-pass ACTIVATIONS, per tensor type, on real models and real text at s = 8192 (bf16).
Models: Qwen2.5-7B (SwiGLU, SiLU on the gate; Qwen2.5-3B if the card has < 20 GB) and Phi-2 (2.7B, GELU "new").
Captured with hooks on a few layers, per type:
  ln_in    input of the first LayerNorm/RMSNorm (the residual stream)
  qkv_in   its output = the attention projections' input
  ln2_in   input of the second norm (Qwen only; Phi runs attention and MLP in parallel from one norm)
  act_in   SiLU / GELU input          act_out  SiLU / GELU output
  down_in  the second linear's input (SwiGLU: silu(gate) * up; GELU MLP: = act_out)
Per type: exact-zero and near-zero shares, entropy of the exponent byte and of the whole 16-bit value, our codec's ratio
(fast and compact, round trip checked), an LCT-style coder (exponent byte Huffman-coded per 1 M values with its table,
sign + mantissa raw) and a bit-plane coder in PlaneZip's spirit (16 planes, each compressed on its own; NOT their code),
one-thread speed of ours; and whether act_out is recomputed BIT-EXACTLY from act_in on the GPU (then it costs 0 bits).
usage: act_bench.py OUT     (SMOKE=1: two tiny random models, CPU, s = 64)"""
import heapq, os, sys, time, json
import numpy as np, torch, zstandard
import mlcodec
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); SMOKE = os.environ.get("SMOKE") == "1"
RES = os.path.join(OUT, "act_results.txt")
def say(s): print(s, flush=True); open(RES, "a").write(s + "\n")
dev = "cuda" if torch.cuda.is_available() else "cpu"
S = 64 if SMOKE else 8192
SAMPLE = 1 << 16 if SMOKE else 1 << 25            # values per type for the LCT / bit-plane estimates and the 1-thread speed
def models():
    if SMOKE:
        from transformers import LlamaConfig, LlamaForCausalLM, PhiConfig, PhiForCausalLM
        torch.manual_seed(0)
        a = LlamaForCausalLM(LlamaConfig(vocab_size=500, hidden_size=64, intermediate_size=160, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128))
        b = PhiForCausalLM(PhiConfig(vocab_size=500, hidden_size=64, intermediate_size=160, num_hidden_layers=3, num_attention_heads=4, max_position_embeddings=128))
        return [("tiny-llama (SiLU)", a, None), ("tiny-phi (GELU)", b, None)]
    from transformers import AutoModelForCausalLM, AutoTokenizer
    big = torch.cuda.get_device_properties(0).total_memory > 20e9 if dev == "cuda" else False
    out = []
    for repo, act in (("Qwen/Qwen2.5-7B" if big else "Qwen/Qwen2.5-3B", "SiLU"), ("microsoft/phi-2", "GELU")):
        out.append(("%s (%s)" % (repo, act), repo, AutoTokenizer.from_pretrained(repo)))
    return out
def text_ids(tok):
    if tok is None: return torch.randint(0, 500, (1, S))
    from datasets import load_dataset
    t = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")["text"])
    ids = tok(t[:400_000], return_tensors="pt")["input_ids"][:, :S]
    assert ids.shape[1] == S, "not enough text for %d tokens" % S
    return ids
def find(layer, *names):
    for n in names:
        m = layer
        for part in n.split("."):
            m = getattr(m, part, None)
            if m is None: break
        if m is not None: return m
    return None
def bits_of(t): return t.detach().to(torch.bfloat16).reshape(-1).contiguous().view(torch.int16).cpu().numpy().copy()
def H(sym, k):
    c = np.bincount(sym.reshape(-1), minlength=k).astype(np.float64); p = c[c > 0] / c.sum(); return float(-(p * np.log2(p)).sum())
def huff_bits(freq):
    """total bits of a Huffman code for these symbol counts (lengths unlimited; table cost added by the caller)"""
    f = [int(x) for x in freq if x > 0]
    if len(f) <= 1: return sum(f)
    h = list(f); heapq.heapify(h); tot = 0
    while len(h) > 1:
        a = heapq.heappop(h); b = heapq.heappop(h); tot += a + b; heapq.heappush(h, a + b)
    return tot
def lct_ratio(u):
    """exponent byte (bits 7..14) Huffman-coded per 1 M values with a 256 x 5-bit length table; sign + mantissa raw"""
    tot = 0
    for i in range(0, u.size, 1 << 20):
        x = u[i:i + (1 << 20)]; e = ((x >> 7) & 0xFF).astype(np.int64)
        tot += huff_bits(np.bincount(e, minlength=256)) + 256 * 5 + 8 * x.size
    return 16.0 * u.size / tot
def plane_ratio(u):
    """16 bit planes, each packed to bytes and compressed with zstd -3 on its own"""
    tot = 0; z = zstandard.ZstdCompressor(level=3)
    for b in range(16):
        tot += len(z.compress(np.packbits(((u >> b) & 1).astype(np.uint8)).tobytes()))
    return u.size * 2.0 / tot
def ours(a16, level, threads):
    x = mlcodec.as_bf16(a16); t0 = time.perf_counter(); c = mlcodec.compress(x, level=level, threads=threads); te = time.perf_counter() - t0
    t0 = time.perf_counter(); d = mlcodec.decompress(c, "bfloat16", a16.shape, threads=threads); td = time.perf_counter() - t0
    d = d.view(torch.int16).numpy() if torch.is_tensor(d) else np.asarray(d).view(np.int16)
    assert np.array_equal(d, a16), "round trip failed"
    return a16.size * 2.0 / len(c), a16.size * 2 / te / 1e6, a16.size * 2 / td / 1e6
TYPES = ("ln_in", "qkv_in", "ln2_in", "act_in", "act_out", "down_in")
say("=== %s | %s | torch %s | s = %d" % (time.strftime("%Y-%m-%d %H:%M"), torch.cuda.get_device_name(0) if dev == "cuda" else "CPU", torch.__version__, S))
for label, src, tok in models():
    if isinstance(src, str):
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
    else:
        model = src.to(torch.bfloat16).to(dev).eval()
    layers = model.model.layers; L = len(layers); pick = sorted({0, L // 4, L // 2, (3 * L) // 4, L - 1})
    cap = {t: [] for t in TYPES}; recompute = []; hooks = []
    for i in pick:
        ly = layers[i]
        n1 = find(ly, "input_layernorm"); n2 = find(ly, "post_attention_layernorm")
        act = find(ly, "mlp.act_fn", "mlp.activation_fn"); down = find(ly, "mlp.down_proj", "mlp.fc2")
        hooks.append(n1.register_forward_pre_hook(lambda m, a: cap["ln_in"].append(bits_of(a[0]))))
        hooks.append(n1.register_forward_hook(lambda m, a, o: cap["qkv_in"].append(bits_of(o))))
        if n2 is not None: hooks.append(n2.register_forward_pre_hook(lambda m, a: cap["ln2_in"].append(bits_of(a[0]))))
        def act_hook(m, a, o):
            cap["act_in"].append(bits_of(a[0])); cap["act_out"].append(bits_of(o))
            recompute.append(bool(torch.equal(m.forward(a[0]).view(torch.int16), o.view(torch.int16))))   # y recomputed from x, bit for bit? (forward(): no hooks, no recursion)
        hooks.append(act.register_forward_hook(act_hook))
        hooks.append(down.register_forward_pre_hook(lambda m, a: cap["down_in"].append(bits_of(a[0]))))
    # Phi-2 was trained on 2048 tokens: longer input would give activations it never produces in use
    s_m = min(S, getattr(model.config, "max_position_embeddings", S) or S)
    ids = text_ids(tok)[:, :s_m].to(dev)
    # Chunked prefill through the base model (no lm_head): on 2026-11-30 a one-shot forward of s = 8192 on a T4 died
    # allocating 4 GiB (attention scores in float32: sm75 has no flash kernel for bf16) before any row was written.
    # Chunks with a KV cache keep the attention matrix at CH x s; the activations are those of the same tokens.
    CH = 16 if SMOKE else 1024; past = None
    with torch.no_grad():
        for i in range(0, ids.shape[1], CH):
            past = model.model(input_ids=ids[:, i:i + CH], past_key_values=past, use_cache=True).past_key_values
    del past
    for h in hooks: h.remove()
    del model
    if dev == "cuda": torch.cuda.empty_cache()
    say("--- %s: s = %d, layers %s of %d; activation output recomputed from its input bit for bit on %s: %s" % (label, s_m, pick, L, dev, all(recompute) and len(recompute) > 0))
    tot_raw = 0; tot_ours = 0.0; tot_lct = 0.0; tot_pl = 0.0
    for t in TYPES:
        if not cap[t]: continue
        a = np.concatenate(cap[t]); cap[t] = None; u = a.view(np.uint16)
        f = u.view(np.int16).view(np.uint16)
        xf = (u.astype(np.uint32) << 16).view(np.float32)
        rms = float(np.sqrt(np.mean(xf[:min(xf.size, 1 << 24)].astype(np.float64) ** 2))) or 1.0
        zero = float(np.mean((u & 0x7FFF) == 0)); near = float(np.mean(np.abs(xf) < 1e-3 * rms))
        he = H(((u >> 7) & 0xFF).astype(np.int64), 256); hv = H(u.astype(np.int64), 65536)
        rf, ef, df = ours(a, 0, os.cpu_count()); rc, ec, dc = ours(a, 1, os.cpu_count())
        smp = a[:SAMPLE]; _, e1, d1 = ours(smp, 0, 1); _, e1c, d1c = ours(smp, 1, 1)
        rl = lct_ratio(smp.view(np.uint16)); rp = plane_ratio(smp.view(np.uint16))
        say("   %-8s %6.0f MB | zeros %5.2f%% near-zero %5.2f%% | H(exponent) %4.2f bits, H(value) %5.2f bits = %4.2fx | ours fast %4.2fx compact %4.2fx (%.2f bits/value) | LCT-style %4.2fx | bit-plane %4.2fx | 1 thread ours fast %4.0f/%4.0f MB/s, compact %4.0f/%4.0f" % (
            t, a.size * 2 / 1e6, 100 * zero, 100 * near, he, hv, 16 / hv, rf, rc, 16 / rc, rl, rp, e1, d1, e1c, d1c))
        tot_raw += a.size * 2; tot_ours += a.size * 2 / rc; tot_lct += a.size * 2 / rl; tot_pl += a.size * 2 / rp
    say("   ALL TYPES, weighted by bytes: ours compact %.2fx | LCT-style %.2fx | bit-plane %.2fx" % (tot_raw / tot_ours, tot_raw / tot_lct, tot_raw / tot_pl))
say("ACT DONE")
