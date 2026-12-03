"""ccore: in the Q8_0 blocks that do not derive from the repository's own safetensors, what differs?
Scale (d) or codes? By how much do the safetensors values differ from what the block encodes? fp16 reading tried."""
import mmap, numpy as np
import lowrank as L
from mlcodec import gguf_repo as G, _ggufq as C
Q = L.remote("ccore/Qwen3.5-4B-3D-Coder", "Qwen3.5-4B-3D-Coder-Q8_0.gguf"); T = {t[0]: t for t in Q.tl}
st, S = L.st_of("ccore/Qwen3.5-4B-3D-Coder")
print("CD safetensors dtypes:", sorted({ct[1] for p in st.parts for ct in p["tl"]}), flush=True)
for gn in ("blk.4.ffn_down.weight", "blk.12.attn_qkv.weight", "blk.20.ffn_gate.weight", "token_embd.weight", "output.weight"):
    t = T.get(gn); h = L.hfname(gn) or {"token_embd.weight": "embed_tokens.weight", "output.weight": "lm_head.weight"}.get(gn)
    k = next((x for x in S if x.endswith(h)), None) if h else None
    if t is None or k is None: print("CD %s: not paired (%s, %s)" % (gn, t is not None, h)); continue
    p, ct = S[k]
    if t[1] != "Q8_0": print("CD %s is %s, skipped" % (gn, t[1])); continue
    n = min(t[2], 32 * 8192); w0 = (t[2] - n) // 2 // 32 * 32; bs = 34; a, b = L.X.span(t, w0, w0 + n); Q.need(a, b)
    with open(Q.path, "rb") as f:
        m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ); act = np.frombuffer(m, np.uint8, n // 32 * bs, t[3] + w0 // 32 * bs).reshape(-1, bs).copy(); m.close()
    x = L.vals(None, ct, w0, w0 + n, st, p).astype(np.float32).reshape(-1, 32)
    for lab, xs in (("plain", x), ("via fp16", G._h16(x))):
        lw = C.lawpred("Q8_0", xs, None, keep=True)[0]; la = C.lawget("Q8_0", act); dok = (lw == la).all(1); cok = (C.encode("Q8_0", act, xs)[0] == 0).all(1)
        print("CD %-24s %s vs %s %s: blocks with d equal %.4f, codes equal %.4f, both %.4f" % (gn, t[1], ct[1], lab, dok.mean(), cok.mean(), (dok & cok).mean()), flush=True)
    d = act[:, :2].copy().view(np.float16).astype(np.float32); q = act[:, 2:].view(np.int8).astype(np.float32); y = q * d
    bad = ~((C.lawpred("Q8_0", x, None, keep=True)[0] == C.lawget("Q8_0", act)).all(1))
    rel = np.abs(x.max(1) - np.abs(x).max(1)) if False else None
    amax_x = np.abs(x).max(1); amax_y = np.abs(y).max(1)
    print("CD %-24s blocks whose d differs: %d of %d | in them median |amax(st) / amax(dequant) - 1| %.2e (in the good blocks %.2e) | median |st - dequant| / d in bad blocks %.3f"
          % (gn, int(bad.sum()), len(bad), float(np.median(np.abs(amax_x[bad] / np.maximum(amax_y[bad], 1e-30) - 1))) if bad.any() else 0, float(np.median(np.abs(amax_x[~bad] / np.maximum(amax_y[~bad], 1e-30) - 1))), float(np.median(np.abs(x[bad] - y[bad]) / np.maximum(d[bad], 1e-30))) if bad.any() else 0), flush=True)
st.close(); Q.close()
