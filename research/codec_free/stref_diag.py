import os, sys, numpy as np
os.environ.setdefault("WORK", os.path.join(os.environ.get("TEMP", "/tmp"), "stref_work"))
import xscore_job as X, stref_probe as P
from mlcodec import gguf_repo as G
up, grepo, gf = "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-fp16.gguf"
files, info = X.ggufs(grepo); R = X.Remote(grepo, gf, dict(files)[gf]); st = P.st_header(up, "model.safetensors")
gt = {t[0]: t for t in R.tl}
for gname, sname in (("blk.0.ffn_down.weight", "model.layers.0.mlp.down_proj.weight"), ("blk.0.ffn_gate.weight", "model.layers.0.mlp.gate_proj.weight"), ("blk.0.attn_q.weight", "model.layers.0.self_attn.q_proj.weight"), ("blk.0.attn_norm.weight", "model.layers.0.input_layernorm.weight")):
    t = gt[gname]; name, ty, n, off, nb = t[:5]; dt, shape, soff = st[sname]; isz = 4 if ty == "F32" else 2
    m = min(n, 1 << 16); R.need(off, off + isz * m); R.f.seek(off); g = np.frombuffer(R.f.read(isz * m), np.float32 if ty == "F32" else np.float16).astype(np.float32)
    p = P.as_f32(P.rng(up, "model.safetensors", soff, soff + 2 * m), dt)
    print("%s %s shape(st) %s | first values gguf %s | upstream %s" % (gname, ty, shape, np.array2string(g[:5], precision=6), np.array2string(p[:5], precision=6)))
    rel = np.abs(g - p) / np.maximum(np.abs(p), 1e-12); print("   same order: median relative difference %.4f, correlation %.4f" % (float(np.median(rel)), float(np.corrcoef(g, p)[0, 1])))
    if len(shape) == 2:
        r, c = shape; rows = max(1, m // c)                                 # the first rows of the GGUF tensor against the first COLUMNS / rows of upstream
        full = P.as_f32(P.rng(up, "model.safetensors", soff, soff + 2 * r * c), dt).reshape(r, c) if r * c <= 8 << 20 else None
        if full is not None:
            R.need(off, off + isz * n); R.f.seek(off); gfull = np.frombuffer(R.f.read(isz * n), np.float16).astype(np.float32)
            for label, cand in (("as stored", full.reshape(-1)), ("transposed", full.T.reshape(-1))):
                cc = cand.astype(np.float16).astype(np.float32); print("   %-10s: bit-equal after the cast %.4f %%, correlation %.4f" % (label, 100 * float((cc == gfull).mean()), float(np.corrcoef(cand, gfull)[0, 1])))
            d = (full.reshape(-1).astype(np.float16).view(np.uint16).astype(np.int32) - gfull.astype(np.float16).view(np.uint16).astype(np.int32)); v, cnt = np.unique(np.clip(d, -6, 6), return_counts=True)
            print("   difference of the f16 bit patterns (clipped to +-6): " + ", ".join("%d: %.1f %%" % (a, 100.0 * b / d.size) for a, b in zip(v, cnt)))
R.close()
