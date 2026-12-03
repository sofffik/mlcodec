"""Qwen2.5-1.5B-Instruct-GGUF fp16 = upstream x scales: (a) two-sided fit for ffn_up (row and column scales),
(b) per column, the float32 factor (multiply or divide by its inverse, neighbours of the median) that reproduces most
values exactly, (c) what the rest look like (off by one fp16 step?)."""
import mmap, numpy as np
import xscore_job as X, xscore2_job as X2
from mlcodec import gguf_repo as G
api = X.api; i = api.model_info("Qwen/Qwen2.5-1.5B-Instruct-GGUF", files_metadata=True); size = {s.rfilename: s.size for s in i.siblings}
F = X.Remote("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-fp16.gguf", size["qwen2.5-1.5b-instruct-fp16.gguf"]); T = {t[0]: t for t in F.tl}
ui = api.model_info("Qwen/Qwen2.5-1.5B-Instruct", files_metadata=True); st = X2.RemoteST("Qwen/Qwen2.5-1.5B-Instruct", [(s.rfilename, s.size) for s in ui.siblings if s.rfilename.endswith(".safetensors")])
STT = {ct[0]: (p, ct) for p in st.parts for ct in p["tl"]}


def get(gn, sn, nr=256):
    t = T[gn]; p, ct = STT[sn]; cols = t[5]; rows = t[2] // cols; nr = min(rows, nr); r0 = (rows - nr) // 2; w0, w1 = r0 * cols, (r0 + nr) * cols
    a, b = X.span(t, w0, w1); F.need(a, b); a2, b2 = X.span(ct, w0, w1); st.need(p, a2, b2)
    with open(F.path, "rb") as f1, open(p["path"], "rb") as f2:
        m1 = mmap.mmap(f1.fileno(), 0, access=mmap.ACCESS_READ); m2 = mmap.mmap(f2.fileno(), 0, access=mmap.ACCESS_READ)
        g = np.frombuffer(m1, np.uint16, w1 - w0, t[3] + 2 * w0).reshape(nr, cols).copy(); u = G._ref_values(m2, ct, w0, w1).reshape(nr, cols).astype(np.float32).copy(); m1.close(); m2.close()
    return g, u


def best_col_factor(g, u, K=48):
    """per column: the float32 factor c (u * c or u / (1/c)) giving most exact fp16 bit patterns"""
    gf = g.view(np.float16).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"): r = np.where(np.abs(u) > 1e-6, gf / u, np.nan)
    c0 = np.nanmedian(r, axis=0).astype(np.float32); best = np.zeros(u.shape[1]); how = np.zeros(u.shape[1], np.int8); exact = np.zeros_like(g, bool)
    for k in range(-K, K + 1):
        c = (c0.view(np.int32) + k).view(np.float32)
        for mode in (0, 1):
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                p = (u * c[None, :]) if mode == 0 else (u / (np.float32(1) / c)[None, :])
            e = p.astype(np.float16).view(np.uint16) == g; s = e.sum(0); upd = s > best
            best = np.where(upd, s, best); how = np.where(upd, mode, how); exact[:, upd] = e[:, upd]
    return exact, how


for gn, sn in (("blk.10.attn_q.weight", "model.layers.10.self_attn.q_proj.weight"), ("blk.0.ffn_down.weight", "model.layers.0.mlp.down_proj.weight"), ("blk.20.ffn_gate.weight", "model.layers.20.mlp.gate_proj.weight")):
    g, u = get(gn, sn); ex, how = best_col_factor(g, u); gf = g.view(np.float16)
    miss = ~ex; d = np.abs(g[miss].astype(np.int32) - (u * 0 + gf.astype(np.float32))[miss].astype(np.float16).view(np.uint16).astype(np.int32)) if False else None
    print("Q3 %-24s %dx%d: exact with the best float32 factor a column %.4f (multiply chosen in %.0f %% of columns)" % (gn, g.shape[0], g.shape[1], ex.mean(), 100.0 * (how == 0).mean()), flush=True)
# ffn_up: two-sided, log-ratio alternating medians
g, u = get("blk.20.ffn_up.weight", "model.layers.20.mlp.up_proj.weight"); gf = g.view(np.float16).astype(np.float32)
with np.errstate(divide="ignore", invalid="ignore"): lr = np.where((np.abs(u) > 1e-6) & (gf != 0), np.log(np.abs(gf / u)), np.nan)
rr = np.zeros(lr.shape[0]); cc = np.zeros(lr.shape[1])
for _ in range(6):
    cc = np.nanmedian(lr - rr[:, None], axis=0); rr = np.nanmedian(lr - cc[None, :], axis=1)
res = lr - rr[:, None] - cc[None, :]
p = (u * np.exp(rr)[:, None].astype(np.float32) * np.exp(cc)[None, :].astype(np.float32)).astype(np.float16).view(np.uint16)
print("Q3 blk.20.ffn_up two-sided: residual log-ratio median |.| %.2e, under 1e-3 in %.1f %% of values; exact with the fitted scales %.4f" % (float(np.nanmedian(np.abs(res))), 100.0 * float(np.nanmean(np.abs(res) < 1e-3)), float((p == g).mean())), flush=True)
st.close(); F.close()
