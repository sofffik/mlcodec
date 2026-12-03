"""Qwen2.5-1.5B-Instruct-GGUF fp16 = published weights with per-channel scales moved? 64 whole rows of a few tensors:
the ratio gguf / upstream per input column (row-to-row spread), and how many values fp16(upstream x c_col) gives exactly."""
import mmap, numpy as np
import xscore_job as X, xscore2_job as X2
from mlcodec import gguf_repo as G
api = X.api; i = api.model_info("Qwen/Qwen2.5-1.5B-Instruct-GGUF", files_metadata=True); size = {s.rfilename: s.size for s in i.siblings}
F = X.Remote("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-fp16.gguf", size["qwen2.5-1.5b-instruct-fp16.gguf"]); T = {t[0]: t for t in F.tl}
ui = api.model_info("Qwen/Qwen2.5-1.5B-Instruct", files_metadata=True); st = X2.RemoteST("Qwen/Qwen2.5-1.5B-Instruct", [(s.rfilename, s.size) for s in ui.siblings if s.rfilename.endswith(".safetensors")])
STT = {ct[0]: (p, ct) for p in st.parts for ct in p["tl"]}
MAP = {"blk.10.attn_q.weight": "model.layers.10.self_attn.q_proj.weight", "blk.10.attn_k.weight": "model.layers.10.self_attn.k_proj.weight",
       "blk.10.attn_v.weight": "model.layers.10.self_attn.v_proj.weight", "blk.10.attn_output.weight": "model.layers.10.self_attn.o_proj.weight",
       "blk.20.ffn_gate.weight": "model.layers.20.mlp.gate_proj.weight", "blk.20.ffn_up.weight": "model.layers.20.mlp.up_proj.weight",
       "blk.0.ffn_down.weight": "model.layers.0.mlp.down_proj.weight", "blk.10.attn_norm.weight": "model.layers.10.input_layernorm.weight",
       "blk.20.ffn_norm.weight": "model.layers.20.post_attention_layernorm.weight", "output.weight": "model.embed_tokens.weight"}
for gn, sn in MAP.items():
    t = T.get(gn); c = STT.get(sn)
    if t is None or c is None: print("Q2 %-26s missing" % gn); continue
    p, ct = c; cols = t[5] if t[5] > 0 else t[2]; rows = t[2] // cols; nr = min(rows, 64); r0 = (rows - nr) // 2; w0, w1 = r0 * cols, (r0 + nr) * cols
    a, b = X.span(t, w0, w1); F.need(a, b); a2, b2 = X.span(ct, w0, w1); st.need(p, a2, b2)
    with open(F.path, "rb") as f1, open(p["path"], "rb") as f2:
        m1 = mmap.mmap(f1.fileno(), 0, access=mmap.ACCESS_READ); m2 = mmap.mmap(f2.fileno(), 0, access=mmap.ACCESS_READ)
        g = G._ref_values(m1, t, w0, w1).reshape(nr, cols).astype(np.float32).copy(); u = G._ref_values(m2, ct, w0, w1).reshape(nr, cols).astype(np.float32).copy(); m1.close(); m2.close()
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(np.abs(u) > 1e-6, g / u, np.nan)
    med = np.nanmedian(r, axis=0).astype(np.float32); spread = np.nanmedian(np.abs(r / med[None, :] - 1), axis=0)
    rowmed = np.nanmedian(r, axis=1); rspread = np.nanmedian(np.abs(r / rowmed[:, None] - 1), axis=1)
    ty16 = t[1] == "F16"
    pred = (u * med[None, :]); exact = float(((pred.astype(np.float16) if ty16 else pred) == (g.astype(np.float16) if ty16 else g)).mean())
    predr = (u * rowmed[:, None].astype(np.float32)); exactr = float(((predr.astype(np.float16) if ty16 else predr) == (g.astype(np.float16) if ty16 else g)).mean())
    print("Q2 %-26s %s %dx%d | per COLUMN ratio: row-to-row spread median %.2e, under 1e-3 in %.0f %% of columns, exact with c_col %.3f | per ROW ratio: spread %.2e, exact with c_row %.3f | ratio range %.3g..%.3g"
          % (gn, t[1], nr, cols, float(np.nanmedian(spread)), 100.0 * float(np.nanmean(spread < 1e-3)), exact, float(np.nanmedian(rspread)), exactr, float(np.nanmin(med)), float(np.nanmax(med))), flush=True)
st.close(); F.close()
