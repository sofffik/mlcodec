"""A float GGUF file that does not match the upstream safetensors bit for bit: how are the two related?
For a few tensors (range requests only): are the upstream bf16 values the fp16 values rounded to bf16, and how many
bits would the fp16 tensor cost given the upstream one?
usage: f16_vs_bf16_probe.py <gguf repo> <float gguf file> <upstream repo>"""
import mmap, os, re, sys, zlib
import numpy as np
os.environ.setdefault("WORK", os.path.join(os.environ.get("TEMP", "/tmp"), "iq_work"))
import xscore_job as X
import xscore2_job as X2
from mlcodec import gguf_repo as G

MAP = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
       "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"}
repo, ff, up = sys.argv[1:4]; files = dict(X.ggufs(repo)[0]); F = X.Remote(repo, ff, files[ff])
info = X.api.model_info(up, files_metadata=True); st = X2.RemoteST(up, [(s.rfilename, s.size) for s in info.siblings if s.rfilename.endswith(".safetensors")])
byname = {t[0]: (p, t) for p in st.parts for t in p["tl"]}; done = 0
def bf16_of(v32):                       # float32 -> bf16 bits, round to nearest even
    u = v32.view(np.uint32).astype(np.uint64); return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
def ent(sym):
    c = np.bincount(sym.reshape(-1).astype(np.int64)); p = c[c > 0] / sym.size; return float(-(p * np.log2(p)).sum())
for t in sorted(F.tl, key=lambda t: -t[4]):
    name, tty, n, off, nb = t[:5]; m = re.match(r"blk\.(\d+)\.(\w+)\.weight$", name)
    if tty not in ("F16", "F32") or not m or m.group(2) not in MAP: continue
    hn = "model.layers.%s.%s.weight" % (m.group(1), MAP[m.group(2)])
    if hn not in byname or byname[hn][1][2] != n: continue
    p, r = byname[hn]; k = min(n, 1 << 21); isz = 2 if tty == "F16" else 4; usz = 4 if r[1] == "F32" else 2
    F.need(off, off + k * isz)
    if not st.need(p, r[3], r[3] + k * usz): continue
    with open(F.path, "rb") as f1, open(p["path"], "rb") as f2:
        a = mmap.mmap(f1.fileno(), 0, access=mmap.ACCESS_READ); b = mmap.mmap(f2.fileno(), 0, access=mmap.ACCESS_READ)
        g = np.frombuffer(a, np.float16 if tty == "F16" else np.float32, k, off).astype(np.float32); u = G._ref_values(b, r, 0, k).copy(); a.close(); b.close()
    gb = bf16_of(g); ub = bf16_of(u) if r[1] != "BF16" else (u.view(np.uint32) >> 16).astype(np.uint16)
    eq = float((g == u).mean()); rnd = float((gb == ub).mean()); near = float((np.abs(gb.astype(np.int32) - ub.astype(np.int32)) <= 1).mean())
    h = g.astype(np.float16).view(np.uint16); pred = u.astype(np.float16).view(np.uint16); x = (h ^ pred); d = (h.astype(np.int32) - pred.astype(np.int32))
    zx = len(zlib.compress(x.tobytes(), 9)) * 8.0 / k; hd = ent(np.clip(d, -64, 64) + 64)
    print("FPROBE %s (%s, upstream %s): equal values %.2f %% | upstream bf16 = fp16 value rounded to bf16 %.2f %% (within one bf16 step %.2f %%) | fp16 given upstream: XOR + zlib %.2f bits a weight, entropy of the difference of the 16-bit codes %.2f bits (16 raw)"
          % (name, tty, r[1], 100 * eq, 100 * rnd, 100 * near, zx, hd), flush=True)
    done += 1
    if done >= 3: break
F.close(); st.close()
