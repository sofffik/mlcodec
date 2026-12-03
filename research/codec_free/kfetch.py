"""Real fixtures for the K-type law: tensors of one quant type from a file of an importance-matrix repository, paired by
name with the float tensors of the upstream safetensors (range requests only). Keeps the first 8192 blocks of the four
largest tensors, the float weights, and each tensor's shape. usage: kfetch.py <gguf repo> <quant file> <type> <upstream repo> <out.npz>
       kfetch.py files <repo>   (lists every file of a repository with its size)"""
import mmap, os, re, sys
import numpy as np
os.environ.setdefault("WORK", os.path.join(os.environ.get("TEMP", "/tmp"), "iq_work"))
import xscore_job as X
import xscore2_job as X2
from mlcodec import gguf_repo as G

MAP = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
       "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"}


def main():
    if sys.argv[1] == "files":
        info = X.api.model_info(sys.argv[2], files_metadata=True)
        for s in sorted(info.siblings, key=lambda s: s.size or 0): print("%10.2f MB  %s" % ((s.size or 0) / 1e6, s.rfilename))
        return
    repo, qf, ty, up, out = sys.argv[1:6]; files = dict(X.ggufs(repo)[0]); Qf = X.Remote(repo, qf, files[qf])
    info = X.api.model_info(up, files_metadata=True); st = X2.RemoteST(up, [(s.rfilename, s.size) for s in info.siblings if s.rfilename.endswith(".safetensors")])
    assert st.ok, "upstream headers not readable"
    byname = {t[0]: (p, t) for p in st.parts for t in p["tl"]}; bs = G.BLOCK[ty][0]; keep = {}; names = []; shapes = []
    dims = {t[0]: t for t in Qf.tl}
    for t in sorted(Qf.tl, key=lambda t: -t[4]):
        name, tty, n, off, nb = t[:5]; m = re.match(r"blk\.(\d+)\.(\w+)\.weight$", name)
        if tty != ty or not m or m.group(2) not in MAP: continue
        hn = "model.layers.%s.%s.weight" % (m.group(1), MAP[m.group(2)])
        if hn not in byname or byname[hn][1][2] != n: continue
        p, r = byname[hn]; wpb = G.BLOCK[ty][1]; nblk = min(nb // bs, 8192 * 256 // wpb); isz = 4 if r[1] == "F32" else 2
        Qf.need(off, off + nblk * bs)
        if not st.need(p, r[3], r[3] + nblk * wpb * isz): continue
        with open(Qf.path, "rb") as f1, open(p["path"], "rb") as f2:
            qm = mmap.mmap(f1.fileno(), 0, access=mmap.ACCESS_READ); fm = mmap.mmap(f2.fileno(), 0, access=mmap.ACCESS_READ)
            blk = np.frombuffer(qm, np.uint8, nblk * bs, off).reshape(nblk, bs).copy(); x = G._ref_values(fm, r, 0, nblk * wpb).reshape(nblk, wpb).copy(); qm.close(); fm.close()
        k = len(names); keep["b%d" % k] = blk; keep["x%d" % k] = x; names.append(name); shapes.append(t[5] if len(t) > 5 else 0)
        if len(names) >= 4: break
    Qf.close(); st.close()
    if not names: print("no paired tensor of type %s" % ty); return
    np.savez(out, names=np.array(names), ty=np.array(ty), cols=np.array(shapes), up=np.array(up), **keep)
    print("saved %s: %s, %d tensors (%s), first dimension %s, %.1f MB" % (out, ty, len(names), ", ".join(names), shapes, os.path.getsize(out) / 1e6))


if __name__ == "__main__":
    main()
