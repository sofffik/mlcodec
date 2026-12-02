"""Contexts and predictors for bf16 weights on a real model (PREDICTION_wctx.md). Ideal code lengths, table cost counted."""
import json, struct, sys, time
import numpy as np

REPO, FILE = "Qwen/Qwen2.5-0.5B", "model.safetensors"
LAYERS = (0, 6, 12, 18, 23)
NAMES = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
TAB = 12.0


def H(sym, ctx=None, nsym=256):
    """total bits: ideal code of sym given ctx, plus TAB bits per used table cell"""
    sym = np.asarray(sym).ravel().astype(np.int64)
    if ctx is None:
        c = np.bincount(sym, minlength=nsym).astype(np.float64); c = c[c > 0]
        return float(-(c * np.log2(c / c.sum())).sum()) + TAB * len(c)
    ctx = np.asarray(ctx).ravel().astype(np.int64); nc = int(ctx.max()) + 1
    j = np.bincount(ctx * nsym + sym, minlength=nc * nsym).reshape(nc, nsym).astype(np.float64); t = j.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        b = np.where(j > 0, -j * np.log2(j / t), 0.0)
    return float(b.sum()) + TAB * int((j > 0).sum())


def cls(e, width=32):
    """exponent -> one of `width` classes around the commonest value"""
    m = int(np.bincount(e.ravel(), minlength=256).argmax()); return np.clip(e.astype(np.int64) - m + width // 2, 0, width - 1)


def med_res(e):
    x = e.astype(np.int64); a = np.zeros_like(x); b = np.zeros_like(x); c = np.zeros_like(x)
    a[:, 1:] = x[:, :-1]; b[1:] = x[:-1]; c[1:, 1:] = x[:-1, :-1]
    p = np.where(c >= np.maximum(a, b), np.minimum(a, b), np.where(c <= np.minimum(a, b), np.maximum(a, b), a + b - c))
    return (x - p) & 255


def shift(e, axis):
    o = np.zeros_like(e)
    if axis == 1: o[:, 1:] = e[:, :-1]
    else: o[1:] = e[:-1]
    return o


def main():
    from huggingface_hub import hf_hub_download
    t0 = time.time(); p = hf_hub_download(REPO, FILE); f = open(p, "rb"); n = struct.unpack("<Q", f.read(8))[0]; head = json.loads(f.read(n)); base = 8 + n
    print("model %s, %.0f MB, downloaded in %.0f s" % (REPO, (base + max(v["data_offsets"][1] for k, v in head.items() if k != "__metadata__")) / 1e6, time.time() - t0), flush=True)

    def load(name):
        m = head[name]; assert m["dtype"] == "BF16", m["dtype"]; f.seek(base + m["data_offsets"][0])
        return np.frombuffer(f.read(m["data_offsets"][1] - m["data_offsets"][0]), "<u2").reshape(m["shape"])
    try:
        import mlcodec
    except Exception as ex:
        mlcodec = None; print("mlcodec not importable:", repr(ex))
    tot = {}; cntd = {}; W = 0

    def add(k, bits, n): tot[k] = tot.get(k, 0.0) + bits; cntd[k] = cntd.get(k, 0) + n

    for L in LAYERS:
        T = {nm: load("model.layers.%d.%s.weight" % (L, nm)) for nm in NAMES}; E = {k: ((v >> 7) & 255).astype(np.uint8) for k, v in T.items()}
        for nm, w in T.items():
            e = E[nm]; n = e.size; r, c = e.shape; W += n; b0 = H(e) + 8.0 * n; add("base", b0, n)
            if mlcodec is not None:
                for lvl, tag in ((0, "shipped coder, default profile"), (1, "shipped coder, compact profile")):
                    add(tag, 8.0 * len(mlcodec.compress(np.ascontiguousarray(w).view(np.float16), level=lvl)), n)
            # 1. calibration by the median exponent
            cm = np.median(e, axis=0).astype(np.int64); ec = ((e - cm[None, :]) & 255); add("1 column median removed", H(ec) + 8.0 * c + 8.0 * n, n)
            rm = np.median(e, axis=1).astype(np.int64); er = ((e - rm[:, None]) & 255); add("1 row median removed", H(er) + 8.0 * r + 8.0 * n, n)
            rm2 = np.median(ec.astype(np.int8), axis=1).astype(np.int64); eb = ((ec.astype(np.int8) - rm2[:, None]) & 255); add("1 column then row median removed", H(eb) + 8.0 * (r + c) + 8.0 * n, n)
            # 2. chain on exponents
            k = cls(e); kl, ku = shift(k, 1), shift(k, 0)
            add("2 exponent given the previous in the row", H(e, kl) + 8.0 * n, n); add("2 exponent given the one above", H(e, ku) + 8.0 * n, n)
            add("2 exponent given both (8 classes each)", H(e, np.clip(kl - 12, 0, 7) * 8 + np.clip(ku - 12, 0, 7)) + 8.0 * n, n)
            # 3. 2-D predictor, unsorted and after sorting rows and columns by mean exponent
            add("3 MED predictor, as stored", H(med_res(e)) + 8.0 * n, n)
            ro = np.argsort(e.mean(1), kind="stable"); co = np.argsort(e.mean(0), kind="stable"); es = e[ro][:, co]
            side = r * np.log2(max(r, 2)) + c * np.log2(max(c, 2))
            add("3 MED predictor, rows and columns sorted by scale", H(med_res(es)) + side + 8.0 * n, n)
            ks = cls(es); add("3 sorted, exponent given left and above classes", H(es, np.clip(shift(ks, 1) - 12, 0, 7) * 8 + np.clip(shift(ks, 0) - 12, 0, 7)) + side + 8.0 * n, n)
            # 4. mantissa and sign given the exponent
            m7 = (w & 127).astype(np.int64); m3 = m7 >> 4; s = (w >> 15).astype(np.int64)
            add("4 top 3 mantissa bits given the exponent", H(e) + H(m3, e, 8) + 5.0 * n, n); add("4 all 7 mantissa bits given the exponent", H(e) + H(m7, e, 128) + 1.0 * n, n)
            add("4 sign given the exponent", H(e) + H(s, e, 2) + 7.0 * n, n)
            add("4 top 3 mantissa bits given exponent, + column median removed", H(ec) + H(m3, e, 8) + 8.0 * c + 5.0 * n, n)
        # 5. pairs
        for a, b in (("mlp.gate_proj", "mlp.up_proj"), ("self_attn.k_proj", "self_attn.v_proj")):
            ea, eb = E[a], E[b]; n2 = ea.size + eb.size; own = H(ea) + H(eb) + 8.0 * n2
            add("5 pair base (%s)" % a.split(".")[1][:4], own, n2)
            add("5 pair: second given the first's class (%s)" % a.split(".")[1][:4], H(ea) + H(eb, cls(ea)) + 8.0 * n2, n2)
            mid = (ea.astype(np.int64) + eb) >> 1; sd = (ea.astype(np.int64) - eb) & 255
            add("5 pair: mid / side (%s)" % a.split(".")[1][:4], H(mid) + H(sd) + 8.0 * n2, n2)
        q, kk, v = E["self_attn.q_proj"], E["self_attn.k_proj"], E["self_attn.v_proj"]; cmq = np.median(q, axis=0).astype(np.int64)
        for nm, e in (("k", kk), ("v", v)):
            add("5 shared input: base (k, v)", H(e) + 8.0 * e.size, e.size)
            add("5 shared input: own column median removed (k, v)", H((e - np.median(e, axis=0).astype(np.int64)[None, :]) & 255) + 8.0 * e.shape[1] + 8.0 * e.size, e.size)
            add("5 shared input: q's column median removed (k, v)", H((e - cmq[None, :]) & 255) + 8.0 * e.size, e.size)
        print("layer %d done, %.0f s" % (L, time.time() - t0), flush=True)
    print("\nWEIGHTS MEASURED: %d (%d layers x %d matrices). Bits per weight; gain = base - cost (positive = smaller)." % (W, len(LAYERS), len(NAMES)))
    b = tot["base"] / W
    for k, v in tot.items():
        if k.startswith("5 "): continue
        print("  %-62s %7.4f   gain %+7.4f bit  (%+.2f %% of the file)" % (k, v / W, b - v / W, 100 * (b - v / W) / b))
    print("PAIRS (bits per weight of the pair)")
    for k, v in tot.items():
        if not k.startswith("5 "): continue
        g = "gate" if "(gate)" in k else "k_pr" if "(k_pr)" in k else "(k, v)"; bk = [x for x in tot if x.startswith("5 ") and "base" in x and (("(%s)" % g) in x or (g == "(k, v)" and "(k, v)" in x))][0]
        print("  %-62s %7.4f   gain %+7.4f bit" % (k, v / cntd[k], (tot[bk] - v) / cntd[k]))
    print("WCTX DONE", flush=True)


if __name__ == "__main__":
    main()
