"""Arm 4 of the llama.cpp comparison: our exact planner, real generation. Qwen2.5-7B, prompt 512 tokens (WikiText-2
test), then 128 greedy tokens, batch 1, KV cache (fp16) on the card. GPU cap 6 GB and 8 GB for EVERYTHING the
allocator holds: weights in their tiers, KV cache, staging buffers, activations, norms (the cap is enforced with
set_per_process_memory_fraction; the peak is measured). Perplexity on WikiText-2 test with llama-perplexity's rule
(chunks of 512 tokens, the second half of each chunk scored).
Reuses place_t4.py up to its cost model (model load, transformers check, coding, decoder, tiers, constants).
usage: ours_gen.py <out dir>   env CAPS="6,8", CHUNKS=200 (SMOKE=1: Qwen2.5-0.5B, caps 0.5/0.7 GB)"""
import os, sys, time, json
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "place_t4.py"), encoding="utf-8").read()
exec(src.split("TOTAL = torch.cuda.get_device_properties")[0])
OUT = os.path.join(W, "ours_gen_results.txt")
CAPS = [float(x) * 1e9 for x in os.environ.get("CAPS", "0.5,0.7" if SMOKE else "6,8").split(",")]
CHUNKS = int(os.environ.get("CHUNKS", "8" if SMOKE else "200")); CTX = 512; GEN = 128 if not SMOKE else 16
TOTAL = torch.cuda.get_device_properties(0).total_memory
from datasets import load_dataset
wiki = "".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
open(os.path.join(W, "wiki.test.raw"), "w", encoding="utf-8").write(wiki)
toks = torch.tensor(tok(wiki)["input_ids"]); say("ours: WikiText-2 test %d tokens (HF tokenizer)" % toks.numel())
KVB = NL * 2 * NKV * (CTX + GEN) * HD * 2
def klayer(i, x, Wf, pos0, cache):
    B, Tn, _ = x.shape; cos, sin = ROPE["all"]; cos, sin = cos[pos0:pos0 + Tn], sin[pos0:pos0 + Tn]
    h = rms(x, SMALL[(i, "input_layernorm.weight")]).half()
    q = F.linear(h, Wf("self_attn.q_proj"), SMALL[(i, "self_attn.q_proj.bias")]).view(B, Tn, NH, HD).transpose(1, 2).float()
    k = F.linear(h, Wf("self_attn.k_proj"), SMALL[(i, "self_attn.k_proj.bias")]).view(B, Tn, NKV, HD).transpose(1, 2).float()
    v = F.linear(h, Wf("self_attn.v_proj"), SMALL[(i, "self_attn.v_proj.bias")]).view(B, Tn, NKV, HD).transpose(1, 2)
    q = (q * cos + rot(q) * sin).half(); k = (k * cos + rot(k) * sin).half()
    if cache is not None:
        cache[i][0][:, :, pos0:pos0 + Tn] = k; cache[i][1][:, :, pos0:pos0 + Tn] = v
        k = cache[i][0][:, :, :pos0 + Tn]; v = cache[i][1][:, :, :pos0 + Tn]
    k = k.repeat_interleave(NH // NKV, 1); v = v.repeat_interleave(NH // NKV, 1)
    a = F.scaled_dot_product_attention(q, k, v, is_causal=(Tn > 1)).transpose(1, 2).reshape(B, Tn, D)
    x = x + F.linear(a, Wf("self_attn.o_proj")).float()
    h = rms(x, SMALL[(i, "post_attention_layernorm.weight")]).half()
    m = F.silu(F.linear(h, Wf("mlp.gate_proj"))) * F.linear(h, Wf("mlp.up_proj"))
    return x + F.linear(m, Wf("mlp.down_proj")).float()
ROPE["all"] = rope(CTX + GEN)
@torch.no_grad()
def kforward(ids, pos0, cache, head):            # head(x_final, Wf) -> result; overlap always on
    comp = torch.cuda.current_stream(); x = EMB[ids].float().to(dev); staged = [None] * len(GROUPS); ev = [None] * len(GROUPS)
    def pre(gi):
        with torch.cuda.stream(copy_stream):
            staged[gi] = {j: upload(T[j]) for j in GROUPS[gi]}; ev[gi] = copy_stream.record_event()
    pre(0); done = [None] * len(GROUPS)
    for gi, grp in enumerate(GROUPS):
        comp.wait_event(ev[gi])
        for d in staged[gi].values():
            for a in d.values(): a.record_stream(comp)
        up = staged[gi]; byk = {T[j]["k"]: j for j in grp}
        def Wf(k, up=up, byk=byk): j = byk[k]; return weight(T[j], up.pop(j))
        if gi < NL: x = klayer(gi, x, Wf, pos0, cache)
        else: y = head(rms(x, SMALL["norm"]).half(), Wf)
        staged[gi] = None; del up; done[gi] = comp.record_event()
        # bound the CPU's run-ahead: group gi is queued; wait until gi-1 has finished on the GPU, so only groups gi and
        # gi+1 hold staging memory (otherwise freed buffers wait for the GPU and memory grows past the cap)
        if gi >= 1: done[gi - 1].synchronize()
        if gi + 1 < len(GROUPS): pre(gi + 1)
    return y
def new_cache(): return [(torch.empty(1, NKV, CTX + GEN, HD, dtype=torch.float16, device=dev), torch.empty(1, NKV, CTX + GEN, HD, dtype=torch.float16, device=dev)) for _ in range(NL)]
def generate(prompt, n):
    cache = new_cache(); out = []
    torch.cuda.synchronize(); t0 = time.perf_counter()
    nxt = kforward(prompt[None], 0, cache, lambda h, Wf: F.linear(h[:, -1], Wf("lm_head")).float().argmax(-1))
    torch.cuda.synchronize(); t1 = time.perf_counter(); out.append(int(nxt))
    for s in range(n - 1):
        nxt = kforward(nxt.view(1, 1).cpu(), CTX + s, cache, lambda h, Wf: F.linear(h[:, -1], Wf("lm_head")).float().argmax(-1)); out.append(int(nxt))
    torch.cuda.synchronize(); t2 = time.perf_counter(); del cache
    return out, t1 - t0, t2 - t1
def ppl(chunks):
    nll, cnt = 0.0, 0
    for c in range(chunks):
        ids = toks[c * CTX:(c + 1) * CTX]
        def head(h, Wf):
            w = Wf("lm_head"); s = 0.0
            for a in range(CTX // 2, CTX - 1, 64):
                b = min(a + 64, CTX - 1); lg = F.linear(h[0, a:b], w).float().log_softmax(-1)
                s += float(-lg.gather(1, ids[a + 1:b + 1].to(dev).view(-1, 1)).sum())
            return s
        nll += kforward(ids[None], 0, None, head); cnt += CTX - 1 - CTX // 2
    return float(np.exp(nll / cnt))
prompt = toks[:CTX]; res = {"rows": []}
say("ours: model %.2f GB fp16 offloadable; KV cache %.0f MB for %d tokens; upload %.1f GB/s; decode %.1f GB/s" % (MODEL / 1e9, KVB / 1e6, CTX + GEN, UP / 1e6, DEC / 1e6))
ACTG = 0.35e9 if not SMOKE else 0.1e9; ref_tokens = None
def attempt(plan, capb, want_ppl):
    torch.cuda.set_per_process_memory_fraction(1.0); place(plan); torch.cuda.empty_cache()
    torch.cuda.set_per_process_memory_fraction(min(1.0, capb / TOTAL)); torch.cuda.reset_peak_memory_stats()
    try:
        generate(prompt, 4)                                                 # warm-up
        toks_out, tp, tg = generate(prompt, GEN); peak = torch.cuda.max_memory_allocated()
    except torch.OutOfMemoryError as e:
        torch.cuda.set_per_process_memory_fraction(1.0); return None, str(e).split(". GPU")[0][:160] + " | allocated %.2f GB reserved %.2f GB" % (torch.cuda.memory_allocated() / 1e9, torch.cuda.memory_reserved() / 1e9)
    p = None
    if want_ppl:
        try: p = ppl(CHUNKS)
        except torch.OutOfMemoryError as e: p = "OOM in perplexity: " + str(e)[:100]
    torch.cuda.set_per_process_memory_fraction(1.0); return (toks_out, tp, tg, peak, p), None
for capb in CAPS:
    for name in ("planner", "ordinary A+P"):
        r = None
        for k in range(5):                                                  # on OOM: weight budget -5% (cap unchanged), up to 4 times
            wb = capb - KVB - SMALLB - ACTG - g_lut.numel() * 2 - k * 0.05 * capb
            plan = planner(wb, (1, 1)) if name == "planner" else fill(wb, "A", "P")
            if plan is None: say("ours cap %.1f GB %s: does not fit (weight budget %.2f GB)" % (capb / 1e9, name, wb / 1e9)); break
            r, err = attempt(plan, capb, name == "planner")
            if r is not None: break
            say("ours cap %.1f GB %s: OUT OF MEMORY under the cap with weight budget %.2f GB: %s" % (capb / 1e9, name, wb / 1e9, err))
        if r is None: continue
        toks_out, tp, tg, peak, p = r
        if ref_tokens is None: ref_tokens = toks_out
        mix = " ".join("%s%d" % (x, plan.count(x)) for x in "ABDCP" if plan.count(x))
        say("ours cap %.1f GB %-13s prefill %.1f tok/s, generation %.2f tok/s, perplexity %s, peak %.2f GB, weight budget %.2f GB (planned card use %.2f), weights on card %.2f GB [%s], same tokens as first arm %s; text: %r" % (
            capb / 1e9, name, CTX / tp, (GEN - 1) / tg, ("%.4f" % p) if isinstance(p, float) else (p or "-"), peak / 1e9, wb / 1e9, card(plan, True) / 1e9, resident(plan) / 1e9, mix, toks_out == ref_tokens, tok.decode(toks_out[:24])))
        res["rows"].append({"cap_gb": capb / 1e9, "arm": name, "prefill_tps": CTX / tp, "gen_tps": (GEN - 1) / tg, "ppl": p, "peak_gb": peak / 1e9, "weight_budget_gb": wb / 1e9, "mix": mix})
        json.dump(res, open(os.path.join(W, "ours_gen.json"), "w"), indent=1)
say("OURS DONE")
