"""Qwen/Qwen2.5-1.5B-Instruct-GGUF fp16: which published weights are its tensors? A few tensors by range requests,
compared value by value (after the cast to fp16) with the Instruct and the base safetensors."""
import mmap, re, numpy as np
import xscore_job as X, xscore2_job as X2
from mlcodec import gguf_repo as G
api = X.api; i = api.model_info("Qwen/Qwen2.5-1.5B-Instruct-GGUF", files_metadata=True); size = {s.rfilename: s.size for s in i.siblings}
F = X.Remote("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-fp16.gguf", size["qwen2.5-1.5b-instruct-fp16.gguf"]); T = {t[0]: t for t in F.tl}
MAP = {"blk.0.ffn_down.weight": "model.layers.0.mlp.down_proj.weight", "blk.10.attn_q.weight": "model.layers.10.self_attn.q_proj.weight",
       "blk.20.ffn_gate.weight": "model.layers.20.mlp.gate_proj.weight", "blk.27.attn_output.weight": "model.layers.27.self_attn.o_proj.weight",
       "token_embd.weight": "model.embed_tokens.weight", "blk.5.attn_norm.weight": "model.layers.5.input_layernorm.weight"}
for up in ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-1.5B"):
    ui = api.model_info(up, files_metadata=True); st = X2.RemoteST(up, [(s.rfilename, s.size) for s in ui.siblings if s.rfilename.endswith(".safetensors")])
    for gn, sn in MAP.items():
        t = T.get(gn); c = next(((p, ct) for p in st.parts for ct in p["tl"] if ct[0] == sn), None)
        if t is None or c is None: print("QR %-28s %s: missing" % (gn, up)); continue
        n = min(t[2], 1 << 16); w0 = (t[2] - n) // 2; p, ct = c
        a, b = X.span(t, w0, w0 + n); F.need(a, b); a2, b2 = X.span(ct, w0, w0 + n); st.need(p, a2, b2)
        with open(F.path, "rb") as f1, open(p["path"], "rb") as f2:
            m1 = mmap.mmap(f1.fileno(), 0, access=mmap.ACCESS_READ); m2 = mmap.mmap(f2.fileno(), 0, access=mmap.ACCESS_READ)
            g = G._ref_values(m1, t, w0, w0 + n).astype(np.float64); u = G._ref_values(m2, ct, w0, w0 + n).astype(np.float64); m1.close(); m2.close()
        eq = float((g.astype(np.float16) == u.astype(np.float16)).mean()); cor = float(np.corrcoef(g, u)[0, 1]); r = float(np.median(np.abs(g) / np.maximum(np.abs(u), 1e-12)))
        print("QR %-28s vs %-28s %s %s: equal after fp16 %.4f | correlation %.4f | median |gguf|/|upstream| %.3f" % (gn, up, t[1], ct[1], eq, cor, r), flush=True)
    st.close()
F.close()
