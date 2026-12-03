"""(a) ccore: its GGUF Q8_0 against its own safetensors and against the base; (b) HauhauCS Q4_K_M against google's QAT
Q4_0: the singular values of the difference (low rank = an edit like abliteration). Range requests; runner only."""
import mmap, re, numpy as np
import xscore_job as X, xscore2_job as X2
from mlcodec import gguf_repo as G, _ggufq as C
api = X.api


def remote(repo, fn):
    i = api.model_info(repo, files_metadata=True); sz = {s.rfilename: s.size for s in i.siblings}; return X.Remote(repo, fn, sz[fn])


def st_of(repo):
    i = api.model_info(repo, files_metadata=True); st = X2.RemoteST(repo, [(s.rfilename, s.size) for s in i.siblings if s.rfilename.endswith(".safetensors")])
    return st, {ct[0]: (p, ct) for p in st.parts for ct in p["tl"]}


def vals(R, t, w0, w1, st=None, p=None):
    if st is None:
        a, b = X.span(t, w0, w1); R.need(a, b)
        with open(R.path, "rb") as f:
            m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ); v = G._ref_values(m, t, w0, w1).astype(np.float64); m.close()
    else:
        a, b = X.span(t, w0, w1); st.need(p, a, b)
        with open(p["path"], "rb") as f:
            m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ); v = G._ref_values(m, t, w0, w1).astype(np.float64); m.close()
    return v


def hfname(gn):
    m = re.match(r"blk\.(\d+)\.(\w+)\.weight", gn)
    if not m: return None
    L, k = m.groups(); mp = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"}
    return ("layers.%s.%s.weight" % (L, mp[k])) if k in mp else None


# (a) ccore
Q = remote("ccore/Qwen3.5-4B-3D-Coder", "Qwen3.5-4B-3D-Coder-Q8_0.gguf"); T = {t[0]: t for t in Q.tl}
for up in ("ccore/Qwen3.5-4B-3D-Coder", "Qwen/Qwen3.5-4B"):
    st, S = st_of(up)
    for gn in ("blk.4.ffn_down.weight", "blk.12.ffn_up.weight", "blk.20.ffn_gate.weight"):
        t = T.get(gn); h = hfname(gn); k = next((x for x in S if x.endswith(h)), None) if h else None
        if t is None or k is None: print("LR ccore %s vs %s: not paired (%s)" % (gn, up, h)); continue
        p, ct = S[k]; n = min(t[2], 32 * 8192); w0 = (t[2] - n) // 2 // 32 * 32
        bs = G.BLOCK["Q8_0"][0]; a, b = X.span(t, w0, w0 + n); Q.need(a, b)
        with open(Q.path, "rb") as f:
            m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ); act = np.frombuffer(m, np.uint8, n // 32 * bs, t[3] + w0 // 32 * bs).reshape(-1, bs).copy(); m.close()
        x = vals(None, ct, w0, w0 + n, st, p).astype(np.float32).reshape(-1, 32)
        ok = (C.encode("Q8_0", act, x)[0] == 0).all(1) & (C.lawpred("Q8_0", x, None, keep=True)[0] == C.lawget("Q8_0", act)).all(1) if C.nlaw("Q8_0") else (C.encode("Q8_0", act, x)[0] == 0).all(1)
        d = G._ref_values(open(Q.path, "rb").read() if False else None, None, 0, 0) if False else None
        print("LR ccore %-22s vs %-28s Q8_0 blocks exact %.4f of %d" % (gn, up, float(ok.mean()), len(ok)), flush=True)
    st.close()
Q.close()
# (b) HauhauCS vs google QAT Q4_0: singular values of the difference of dequantised weights
H = remote("HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced", "Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf"); TH = {t[0]: t for t in H.tl}
gi = api.model_info("google/gemma-4-12B-it-qat-q4_0-gguf", files_metadata=True); gf = [s.rfilename for s in gi.siblings if s.rfilename.endswith(".gguf") and "mmproj" not in s.rfilename.lower()][0]
Gq = remote("google/gemma-4-12B-it-qat-q4_0-gguf", gf); TG = {t[0]: t for t in Gq.tl}
print("LR google file %s; HauhauCS tensors %d, google tensors %d, common names %d" % (gf, len(TH), len(TG), len(set(TH) & set(TG))), flush=True)
for gn in ("blk.10.attn_output.weight", "blk.10.ffn_down.weight", "blk.10.attn_q.weight", "blk.30.ffn_down.weight"):
    th, tg = TH.get(gn), TG.get(gn)
    if th is None or tg is None or th[2] != tg[2]: print("LR hauhau %s: not comparable" % gn); continue
    c = th[5]; rows = th[2] // c; nr = min(rows, 1024); r0 = (rows - nr) // 2
    a = vals(H, th, r0 * c, (r0 + nr) * c).reshape(nr, c); b = vals(Gq, tg, r0 * c, (r0 + nr) * c).reshape(nr, c)
    s = np.linalg.svd(a - b, compute_uv=False); e = s ** 2 / (s ** 2).sum()
    print("LR hauhau %-26s %s vs %s %dx%d | |diff|/|w| %.3f | singular values top 6 %s (median %.3g) | energy in top 1 / 4 / 32: %.3f / %.3f / %.3f"
          % (gn, th[1], tg[1], nr, c, float(np.linalg.norm(a - b) / np.linalg.norm(b)), np.round(s[:6], 3).tolist(), float(np.median(s)), e[0], e[:4].sum(), e[:32].sum()), flush=True)
H.close(); Gq.close()
