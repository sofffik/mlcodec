"""ccore Q8_0 against its own F16 safetensors: which rounding reproduces the codes? (ggml roundf with the unrounded
scale = cq; numpy's round-half-even; x / d instead of x * (1/d); the scale in float64)"""
import mmap, numpy as np
import lowrank as L
from mlcodec import _ggufq as C
Q = L.remote("ccore/Qwen3.5-4B-3D-Coder", "Qwen3.5-4B-3D-Coder-Q8_0.gguf"); T = {t[0]: t for t in Q.tl}
st, S = L.st_of("ccore/Qwen3.5-4B-3D-Coder")
for gn in ("blk.4.ffn_down.weight", "blk.20.ffn_gate.weight", "token_embd.weight"):
    t = T[gn]; h = L.hfname(gn) or "embed_tokens.weight"; k = next(x for x in S if x.endswith(h)); p, ct = S[k]
    n = 32 * 8192; w0 = (t[2] - n) // 2 // 32 * 32; a, b = L.X.span(t, w0, w0 + n); Q.need(a, b)
    with open(Q.path, "rb") as f:
        m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ); act = np.frombuffer(m, np.uint8, n // 32 * 34, t[3] + w0 // 32 * 34).reshape(-1, 34).copy(); m.close()
    x = L.vals(None, ct, w0, w0 + n, st, p).astype(np.float32).reshape(-1, 32); q = act[:, 2:].view(np.int8).astype(np.int32)
    res = {"predict (stored scale)": (C.encode("Q8_0", act, x)[0] == 0).all(1)}
    for i, cq in enumerate(C.CQ_TRY): res["cq%d (ggml, unrounded scale)" % i] = (C.encode("Q8_0", act, x, None, cq=cq)[0] == 0).all(1)
    amax = np.abs(x).max(1, keepdims=True); d = (amax / np.float32(127)).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        idv = np.where(d == 0, np.float32(0), np.float32(1) / d).astype(np.float32)
        res["numpy round-half-even x*id"] = (np.clip(np.round(x * idv), -128, 127).astype(np.int32) == q).all(1)
        res["numpy round-half-even x/d"] = (np.clip(np.round(np.where(d == 0, 0, x / d)), -128, 127).astype(np.int32) == q).all(1)
        res["ties away x/d"] = (np.clip(np.trunc(np.where(d == 0, 0, x / d) + np.copysign(0.5, x)), -128, 127).astype(np.int32) == q).all(1)
        d64 = amax.astype(np.float64) / 127.0
        res["round-half-even, float64"] = (np.clip(np.round(np.where(d64 == 0, 0, x.astype(np.float64) / d64)), -128, 127).astype(np.int32) == q).all(1)
    print("C2 %-24s %s" % (gn, " | ".join("%s %.4f" % (k_, float(v.mean())) for k_, v in res.items())), flush=True)
st.close(); Q.close()
