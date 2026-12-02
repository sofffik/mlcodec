"""Storing a teacher's per-token output distribution for distillation: bytes/token against damage.
Teacher Qwen2.5-1.5B (vocabulary 151,936), student Qwen2.5-0.5B (same tokenizer), wikitext-103, sequences of 1024.
Phase stats:   teacher over N_STATS tokens; every coding's KL both ways (where finite), real coded bytes on a subset with
               the round trip checked, lossless full-vocabulary bytes (our codec, vocabulary axis and position axis).
Phase student: the student distilled for N_TRAIN tokens on each coding's reconstruction (teacher run on the fly, coded
               and decoded per batch), 2 seeds; held-out KL(teacher || student) and next-token cross-entropy.
Codings: top-k bf16 (renormalised, as usually trained; and with a uniform tail that keeps the missing mass),
         DistillKit-style (a reproduction of the idea from its code, see dk_code), ours: entries with p >= tau, sqrt(p)
         quantised with step q, indices gap-coded, the rest a uniform tail that keeps the missing mass.
usage: distill_bench.py OUT <stats | student | all>       SMOKE=1: tiny random models on the CPU, random tokens"""
import os, sys, time, json, math
import numpy as np, torch, torch.nn.functional as F, zstandard
OUT = sys.argv[1]; PHASE = sys.argv[2]; os.makedirs(OUT, exist_ok=True); SMOKE = os.environ.get("SMOKE") == "1"
RES = os.path.join(OUT, "distill_results.txt"); STATS = os.path.join(OUT, "distill_stats.json")
def say(s): print(s, flush=True); open(RES, "a", encoding="utf-8").write(s + "\n")
dev = "cuda" if torch.cuda.is_available() else "cpu"
SEQ = 64 if SMOKE else 1024
N_STATS = int(os.environ.get("N_STATS", 4096 if SMOKE else 10_000_000))
N_GRID = 1024 if SMOKE else 500_000            # tokens for the (tau, q) sweep that picks our operating points
N_BYTES = 1024 if SMOKE else 65_536            # tokens whose codes are really written, compressed and decoded
N_LOSSLESS = 128 if SMOKE else 2048            # tokens of full bf16 logits coded losslessly
N_TRAIN = int(os.environ.get("N_TRAIN", 2048 if SMOKE else 2_000_000)); N_EVAL = 1024 if SMOKE else 204_800
GA = 2 if SMOKE else 8; LR = 1e-5; SEEDS = (0, 1)
ZC = zstandard.ZstdCompressor(level=19); ZD = zstandard.ZstdDecompressor()
SLOW = dev == "cuda" and "T4" in torch.cuda.get_device_name(0) and not SMOKE     # no bf16 tensor cores: about 3x slower
if SLOW: N_STATS = min(N_STATS, 3_000_000); N_TRAIN = min(N_TRAIN, 1_000_000)

# ----------------------------------------------------------------------------------------------------- models and data
def load_models():
    if SMOKE:
        from transformers import Qwen2Config, Qwen2ForCausalLM
        torch.manual_seed(0)
        t = Qwen2ForCausalLM(Qwen2Config(vocab_size=1000, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256))
        torch.manual_seed(1)
        s = Qwen2ForCausalLM(Qwen2Config(vocab_size=1000, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256, tie_word_embeddings=True))
        return t.to(torch.bfloat16).to(dev).eval(), s, None
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B", dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
    s = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.float32, attn_implementation="sdpa")
    return t, s, AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")
def token_seqs(tok, split, n):
    """n tokens of real text cut into sequences of SEQ"""
    if tok is None:
        g = torch.Generator().manual_seed(7 if split == "train" else 8); return torch.randint(0, 1000, (n // SEQ, SEQ), generator=g)
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)["text"]
    ids, have, i = [], 0, 0
    while have < n and i < len(ds):
        chunk = "".join(ds[i:i + 20000]); i += 20000
        x = tok(chunk, return_tensors=None)["input_ids"]; ids.extend(x); have += len(x)
    assert have >= n - SEQ, "not enough text: %d of %d tokens" % (have, n)
    a = torch.tensor(ids[: (min(have, n) // SEQ) * SEQ]); return a.view(-1, SEQ)
@torch.no_grad()
def teacher_logits(t, ids):
    """bf16 logits exactly as the teacher produces them (the 'true' distribution is their fp32 softmax)"""
    h = t.model(input_ids=ids.to(dev).view(1, -1)).last_hidden_state
    return t.lm_head(h)[0]                                                         # [SEQ, V] bf16

# ----------------------------------------------------------------------------------------------------------- codings
def topk_code(lp, k, tail):
    v, idx = lp.topk(k, dim=-1); vb = v.to(torch.bfloat16).float()               # values stored as bf16 logprobs
    q = torch.zeros_like(lp)
    if tail:                                                                       # keep the missing mass, spread uniformly
        head = vb.exp(); r = (1 - head.sum(-1, keepdim=True)).clamp_min(1e-12)
        q += r / (lp.shape[-1] - k); q.scatter_(-1, idx, head); q /= q.sum(-1, keepdim=True)
    else:
        q.scatter_(-1, idx, torch.softmax(vb, -1))                                 # renormalised over the top k
    return q, {"idx": idx.to(torch.int32), "val": vb.to(torch.bfloat16)}
def topk_bytes(st):
    a = st["idx"].cpu().numpy().tobytes(); b = st["val"].view(torch.int16).cpu().numpy().tobytes()
    assert ZD.decompress(ZC.compress(a)) == a and ZD.decompress(ZC.compress(b)) == b
    return len(a) + len(b), len(ZC.compress(a)) + len(ZC.compress(b))
def ours_code(lp, tau, q):
    p = lp.exp(); k = torch.round(p.sqrt() / q); head = (p >= tau) & (k >= 1)
    ph = torch.where(head, (k * q) ** 2, torch.zeros_like(p))
    r = (1 - ph.sum(-1, keepdim=True)).clamp_min(1e-12); nt = (~head).sum(-1, keepdim=True).clamp_min(1)
    out = torch.where(head, ph, r / nt); out /= out.sum(-1, keepdim=True)
    n_head = head.sum(-1).float()
    return out, {"head": head, "k": k}, n_head
def ours_rebuild(head_rows, head_cols, kv, T, V, q):
    ph = torch.zeros(T, V, device=dev); ph[head_rows, head_cols] = (kv.float() * q) ** 2
    head = torch.zeros(T, V, dtype=torch.bool, device=dev); head[head_rows, head_cols] = True
    r = (1 - ph.sum(-1, keepdim=True)).clamp_min(1e-12); nt = (~head).sum(-1, keepdim=True).clamp_min(1)
    out = torch.where(head, ph, r / nt); return out / out.sum(-1, keepdim=True)
def varint(v):
    v = np.asarray(v, np.uint64); nb = 1 + (v >= 1 << 7).astype(np.int64) + (v >= 1 << 14) + (v >= 1 << 21) + (v >= 1 << 28)
    buf = np.zeros(int(nb.sum()), np.uint8); pos = np.concatenate([[0], np.cumsum(nb)[:-1]]).astype(np.int64)
    for j in range(5):
        m = nb > j
        buf[pos[m] + j] = (((v[m] >> np.uint64(7 * j)) & np.uint64(0x7F)) | ((nb[m] > j + 1).astype(np.uint64) << np.uint64(7))).astype(np.uint8)
    return buf.tobytes()
def unvarint(b):
    b = np.frombuffer(b, np.uint8).astype(np.uint64)
    if b.size == 0: return np.zeros(0, np.uint64)
    end = (b & np.uint64(0x80)) == 0
    gid = np.concatenate([[0], np.cumsum(end)[:-1]]).astype(np.int64)
    start = np.concatenate([[0], np.nonzero(end)[0][:-1] + 1]).astype(np.int64); pos = np.arange(b.size) - start[gid]
    w = ((b & np.uint64(0x7F)) << (np.uint64(7) * pos.astype(np.uint64))).astype(np.float64)
    return np.bincount(gid, weights=w, minlength=int(end.sum())).astype(np.uint64)
def sparse_bytes(head, vals):
    """a sparse code written for real: per-token count, gap-coded indices, integer values (varints, zstd -19 each);
    returns raw and compressed bytes and the DECODED rows, cols, values"""
    T = head.shape[0]
    rows, cols = head.nonzero(as_tuple=True); cnt = torch.bincount(rows, minlength=T)
    first = torch.ones_like(rows, dtype=torch.bool); first[1:] = rows[1:] != rows[:-1]
    gaps = cols.clone(); gaps[1:] = torch.where(first[1:], cols[1:], cols[1:] - cols[:-1])
    s = [varint(x.cpu().numpy()) for x in (cnt, gaps, vals[rows, cols].long())]
    z = [ZC.compress(x) for x in s]
    c2, g2, k2 = [unvarint(ZD.decompress(x)) for x in z]
    rows2 = np.repeat(np.arange(T), c2.astype(np.int64)); cs = np.cumsum(g2.astype(np.int64))
    starts = (np.cumsum(c2) - c2).astype(np.int64); base = np.concatenate([[0], cs])[starts]; cols2 = cs - base[rows2]
    tt = lambda a: torch.from_numpy(np.asarray(a).astype(np.int64)).to(dev)
    return sum(len(x) for x in s), sum(len(x) for x in z), tt(rows2), tt(cols2), tt(k2)
def ours_bytes(st, q, ref):
    T, V = st["head"].shape; raw, z, r, c, k = sparse_bytes(st["head"], st["k"])
    assert torch.equal(ours_rebuild(r, c, k, T, V, q), ref), "ours: decoded code does not rebuild the same distribution"
    return raw, z
# Reproduction of the IDEA of Arcee DistillKit's budget profile (distillkit/compression, README "budget": k = 50,
# exact_k = 1 in bf16, the other 49 sorted logprobs fitted by least squares on the terms [1, t, sqrt t] over the rank t,
# coefficients float32, indices bit-packed at ceil(log2 V) bits, no residual bins, no delta coding). Their student loss
# default (missing = ZERO): teacher probabilities exp(stored logprob) on the 50 stored tokens only, NOT renormalised.
DK_K, DK_EXACT = 50, 1
def dk_code(lp):
    v, idx = lp.topk(DK_K, dim=-1)
    ex = v[:, :DK_EXACT].to(torch.bfloat16).float()
    t = torch.arange(DK_K - DK_EXACT, device=lp.device, dtype=torch.float32)
    B = torch.stack([torch.ones_like(t), t, t.sqrt()], 1)
    coef = (v[:, DK_EXACT:] @ torch.linalg.pinv(B, rtol=1e-5).T).float()
    rec = torch.cat([ex, coef @ B.T], 1)
    q = torch.zeros_like(lp); q.scatter_(-1, idx, rec.exp())
    return q, {"idx": idx.to(torch.int64), "ex": ex.to(torch.bfloat16), "coef": coef, "V": lp.shape[-1]}
def dk_bytes(st):
    bits = int(math.ceil(math.log2(st["V"]))); idx = st["idx"].cpu().numpy().astype(np.uint64)
    pk = np.packbits(((idx.reshape(-1, 1) >> np.arange(bits, dtype=np.uint64)) & np.uint64(1)).astype(np.uint8), axis=None).tobytes()
    un = np.unpackbits(np.frombuffer(pk, np.uint8))[: idx.size * bits].reshape(-1, bits).astype(np.uint64)
    assert np.array_equal((un << np.arange(bits, dtype=np.uint64)).sum(1), idx.reshape(-1)), "dk: index packing round trip"
    rest = st["ex"].view(torch.int16).cpu().numpy().tobytes() + st["coef"].cpu().numpy().tobytes()
    return len(pk) + len(rest), len(ZC.compress(pk)) + len(ZC.compress(rest))
# Reproduction of the IDEA of Random-Sampling KD (arXiv 2503.16870): RS_N draws from the teacher's own distribution,
# stored as (token, count); the target count / RS_N is UNBIASED. Their format is 3 B per distinct token (17-bit id +
# 7-bit count); here the same content is written as varints + zstd. Draws are fixed per sequence (seeded), as if stored.
RS_N = 64
def rs_code(lp, seed):
    g = torch.Generator(device=lp.device).manual_seed(seed)
    draws = torch.multinomial(lp.exp(), RS_N, replacement=True, generator=g)
    cnt = torch.zeros_like(lp); cnt.scatter_add_(1, draws, torch.ones_like(draws, dtype=cnt.dtype))
    return cnt / RS_N, {"cnt": cnt}
def rs_bytes(st, ref):
    raw, z, r, c, k = sparse_bytes(st["cnt"] > 0, st["cnt"])
    q = torch.zeros_like(ref); q[r, c] = k.float() / RS_N
    assert torch.equal(q, ref), "rs: decoded code does not rebuild the same targets"
    return raw, z
def code(lp, spec, seq_id):
    """(reconstruction used as the training target, streams) for a coding spec"""
    if spec[0] == "top": return topk_code(lp, int(spec[1]), bool(spec[2]))
    if spec[0] == "dk": return dk_code(lp)
    if spec[0] == "rs": return rs_code(lp, seq_id)
    q, st, _ = ours_code(lp, float(spec[1]), float(spec[2])); return q, st
def kl_both(lp, q):
    """per-token KL(teacher || code) (inf where the code has zeros) and KL(code || teacher), the code renormalised"""
    q = q / q.sum(-1, keepdim=True)
    p = lp.exp(); lq = torch.where(q > 0, q.log(), torch.full_like(q, -1e30))
    fwd = torch.where(q > 0, p * (lp - lq), torch.where(p > 0, torch.full_like(p, float("inf")), torch.zeros_like(p))).sum(-1)
    rev = torch.where(q > 0, q * (lq - lp), torch.zeros_like(q)).sum(-1)
    return fwd, rev

# -------------------------------------------------------------------------------------------------------- phase stats
def lossless(t, seqs):
    import mlcodec
    lg = torch.cat([teacher_logits(t, s) for s in seqs[: max(1, N_LOSSLESS // SEQ)]]).cpu()
    a16 = lg.view(torch.int16).numpy(); T, V = a16.shape; out = []
    pa = np.ascontiguousarray(a16.T)                                   # [V, T]: one row per vocabulary entry
    dl = pa.copy(); dl[:, 1:] = (pa[:, 1:].astype(np.int32) - pa[:, :-1]).astype(np.int16)   # bit-pattern difference to the previous position
    for name, arr in (("vocabulary axis", a16), ("position axis", pa), ("position axis, difference to the previous token", dl)):
        c = mlcodec.compress(mlcodec.as_bf16(arr), level=1, threads=os.cpu_count())
        d = mlcodec.decompress(c, "bfloat16", arr.shape, threads=os.cpu_count())
        d = d.view(torch.int16).numpy() if torch.is_tensor(d) else np.asarray(d).view(np.int16)
        assert np.array_equal(d, arr), "lossless round trip failed"
        if arr is dl: assert np.array_equal(np.cumsum(d.astype(np.int64), 1).astype(np.int16), pa), "difference does not undo"
        zs = len(ZC.compress(arr.tobytes()))
        out.append((name, len(c) / T, arr.size * 2 / len(c), zs / T))
    return T, V, out
def stats(t, tok):
    seqs = token_seqs(tok, "train", N_STATS); V = None
    T, V, ll = lossless(t, seqs)
    for name, bpt, r, zs in ll:
        say("   lossless full distribution, bf16 logits, %s: ours compact %.0f B/token (%.2fx; raw %d B/token), zstd -19 %.0f B/token, round trip exact" % (name, bpt, r, 2 * V, zs))
    # sweep (tau, q) on the first N_GRID tokens: mean KL(teacher || code) and real bytes on the first N_BYTES
    grid = [(tau, q) for q in (1 / 16, 1 / 32, 1 / 64, 1 / 128, 1 / 256) for tau in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5) if tau >= q * q / 4 / 4]
    acc = {g: [0.0, 0.0, 0.0, 0.0] for g in grid}; byt = {g: [0, 0] for g in grid}; ntok = 0
    for i, s in enumerate(seqs[: max(1, N_GRID // SEQ)]):
        lp = torch.log_softmax(teacher_logits(t, s).float(), -1)
        for g in grid:
            q, st, nh = ours_code(lp, *g); f, _ = kl_both(lp, q)
            p = lp.exp(); tail = ~st["head"]
            m = q.masked_fill(st["head"], 1.0); pred_tail = torch.where(tail, p * (lp - m.log()) - p + m, torch.zeros_like(p)).sum(-1)   # generalised KL terms: >= 0 each
            acc[g][0] += f.sum().item(); acc[g][1] += nh.sum().item(); acc[g][2] += pred_tail.sum().item()
            if ntok < N_BYTES: b = ours_bytes(st, g[1], q); byt[g][0] += b[0]; byt[g][1] += b[1]
        ntok += lp.shape[0]
    nb = min(ntok, N_BYTES); res = {}
    say("   sweep of ours over %d tokens (bytes on %d): tau, q -> B/token (zstd), mean head entries, KL(teacher||code), predicted = head 2*n*q^2/12 (Hellinger, rounding of sqrt p) + tail exact (generalised KL)" % (ntok, nb))
    for g in grid:
        kl = acc[g][0] / ntok; nh = acc[g][1] / ntok; pred = 2 * nh * g[1] ** 2 / 12 + acc[g][2] / ntok
        res["%g,%g" % g] = {"bytes": byt[g][1] / nb, "raw": byt[g][0] / nb, "kl": kl, "pred": pred, "n_head": nh}
        say("     tau %-6g q 1/%-4d -> %7.1f B/token | %6.1f entries | KL %.5f | predicted %.5f (x%.2f)" % (g[0], round(1 / g[1]), byt[g][1] / nb, nh, kl, pred, pred / kl if kl > 0 else float("nan")))
    # pick our two operating points: least KL with bytes <= top-32's raw 192 B, and <= 64 B
    def pick(budget):
        ok = [(v["kl"], k) for k, v in res.items() if v["bytes"] <= budget]; return min(ok)[1] if ok else min(res, key=lambda k: res[k]["bytes"])
    chosen = {"ours_192": pick(192.0), "ours_64": pick(64.0)}
    say("   chosen: " + ", ".join("%s = tau,q %s" % kv for kv in chosen.items()))
    # main codings over all N_STATS tokens
    codings = {"top8": ("top", 8, False), "top32": ("top", 32, False), "top128": ("top", 128, False),
               "top32_tail": ("top", 32, True), "dk": ("dk",), "rs": ("rs",)}
    for nm, key in chosen.items(): codings[nm] = ("ours",) + tuple(float(x) for x in key.split(","))
    tot = {c: [0.0, 0.0, 0, 0] for c in codings}; ntok = 0; mass = 0.0; uniq = 0.0; t0 = time.time()
    for i, s in enumerate(seqs):
        lp = torch.log_softmax(teacher_logits(t, s).float(), -1)
        mass += lp.topk(32, -1).values.exp().sum().item()
        for c, spec in codings.items():
            q, st = code(lp, spec, i)
            f, r = kl_both(lp, q); tot[c][0] += f.sum().item(); tot[c][1] += r.sum().item()
            if spec[0] == "rs": uniq += (st["cnt"] > 0).sum().item()
            if ntok < N_BYTES:
                b = {"top": lambda: topk_bytes(st), "dk": lambda: dk_bytes(st), "rs": lambda: rs_bytes(st, q),
                     "ours": lambda: ours_bytes(st, spec[2], q)}[spec[0]](); tot[c][2] += b[0]; tot[c][3] += b[1]
        ntok += lp.shape[0]
        if i % 500 == 0: print("stats %d / %d tokens, %.0f s" % (ntok, len(seqs) * SEQ, time.time() - t0), flush=True)
    nb = min(ntok, N_BYTES)
    say("   over %d teacher tokens: mean probability mass in the top 32 = %.4f; random sampling: %.1f distinct tokens per position of %d draws (their format 3 B each = %.0f B/token)" % (
        ntok, mass / ntok, uniq / ntok, RS_N, 3 * uniq / ntok))
    for c in codings:
        if tot[c][2] == 0: say("   %-11s not run" % c); continue
        res[c] = {"raw": tot[c][2] / nb, "bytes": tot[c][3] / nb, "kl_fwd": tot[c][0] / ntok, "kl_rev": tot[c][1] / ntok, "spec": list(codings[c])}
        say("   %-11s %7.1f B/token raw, %7.1f zstd | KL(teacher||code) %s | KL(code||teacher) %.5f" % (
            c, res[c]["raw"], res[c]["bytes"], "%.5f" % res[c]["kl_fwd"] if math.isfinite(res[c]["kl_fwd"]) else "inf (zeros)", res[c]["kl_rev"]))
    res["_chosen"] = chosen; res["_lossless"] = ll; json.dump(res, open(STATS, "w"), indent=1)

# ------------------------------------------------------------------------------------------------------ phase student
def student_arms():
    st = json.load(open(STATS)); arms = {"full": ("full",)}
    for c in ("top32", "top32_tail", "dk", "rs", "ours_192", "ours_64"):
        if c in st: arms[c] = tuple(st[c]["spec"])
    return arms, st
@torch.no_grad()
def evaluate(t, s, seqs):
    s.eval(); kl = ce = 0.0; n = 0
    for x in seqs:
        lp = torch.log_softmax(teacher_logits(t, x).float(), -1)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            ls = torch.log_softmax(s(input_ids=x.to(dev).view(1, -1)).logits[0].float(), -1)
        kl += (lp.exp() * (lp - ls)).sum().item(); ce += F.nll_loss(ls[:-1], x[1:].to(dev), reduction="sum").item(); n += x.numel()
    s.train(); return kl / n, ce / (n - len(seqs))
def student(t, s0, tok):
    arms, st = student_arms(); train = token_seqs(tok, "train", N_TRAIN); ev = token_seqs(tok, "validation", N_EVAL)
    init = {k: v.clone() for k, v in s0.state_dict().items()}
    s0.load_state_dict(init); s = s0.to(dev); k0, c0 = evaluate(t, s, ev)
    say("   student before distillation: held-out KL(teacher||student) %.5f, cross-entropy %.4f (%d tokens)" % (k0, c0, ev.numel()))
    rows = {}
    for arm, spec in arms.items():
        for seed in SEEDS:
            s.load_state_dict(init); s.train(); opt = torch.optim.AdamW(s.parameters(), lr=LR, weight_decay=0.0)
            order = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed)); steps = len(order) // GA; t0 = time.time(); kls = 0.0
            for stp in range(steps):
                for g in range(GA):
                    x = train[order[stp * GA + g]]
                    with torch.no_grad():
                        lp = torch.log_softmax(teacher_logits(t, x).float(), -1)
                        q = lp.exp() if spec[0] == "full" else code(lp, spec, 1_000_000 + int(order[stp * GA + g]))[0]
                        kls += kl_both(lp, q)[1].mean().item()
                    with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                        ls = torch.log_softmax(s(input_ids=x.to(dev).view(1, -1)).logits[0].float(), -1)
                    loss = -(q * ls).sum(-1).mean() / GA; loss.backward()
                torch.nn.utils.clip_grad_norm_(s.parameters(), 1.0)
                for gr in opt.param_groups: gr["lr"] = LR * min(1.0, (stp + 1) / 20)
                opt.step(); opt.zero_grad(set_to_none=True)
            k1, c1 = evaluate(t, s, ev); rows[(arm, seed)] = (k1, c1)
            say("   %-11s seed %d: %d steps, %.0f s | held-out KL(teacher||student) %.5f, cross-entropy %.4f | mean KL(code||teacher) of its targets %.5f" % (
                arm, seed, steps, time.time() - t0, k1, c1, kls / max(1, steps * GA)))
    say("   CHANGE vs the lossless arm, per seed (same data order): arm: dKL_student, dCE | stored-target KL(teacher||code), KL(code||teacher)")
    for arm, spec in arms.items():
        if arm == "full": continue
        d = ["%+.5f, %+.4f" % (rows[(arm, sd)][0] - rows[("full", sd)][0], rows[(arm, sd)][1] - rows[("full", sd)][1]) for sd in SEEDS]
        kf = st.get(arm, {}).get("kl_fwd", float("nan")); kr = st.get(arm, {}).get("kl_rev", float("nan"))
        say("     %-11s %s | %s, %.5f" % (arm, " ; ".join(d), "%.5f" % kf if math.isfinite(kf) else "inf", kr))
    nz = [rows[("full", sd)][0] for sd in SEEDS]; say("   seed noise (lossless arm, two seeds): KL %.5f vs %.5f" % tuple(nz))

say("=== %s | %s | torch %s | phase %s" % (time.strftime("%Y-%m-%d %H:%M"), torch.cuda.get_device_name(0) if dev == "cuda" else "CPU", torch.__version__, PHASE))
T_, S_, TOK = load_models()
if PHASE in ("stats", "all"): stats(T_, TOK)
if PHASE in ("student", "all"): student(T_, S_, TOK)
say("DISTILL %s DONE" % PHASE)
