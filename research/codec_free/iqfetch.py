"""Real fixtures for the codebook types: for one quantised file and its float partner, the first 8192 blocks of the
four largest tensors of the wanted type and the float weights they were made from, fetched by range requests and kept
as one .npz (blocks uint8 (n, block bytes), floats float32 (n, 256)). Nothing else is downloaded.
usage: iqfetch.py <repo> <float file> <quant file> <type> <out.npz>     |     iqfetch.py list <repo>"""
import collections, mmap, os, sys
import numpy as np
os.environ.setdefault("WORK", os.path.join(os.environ.get("TEMP", "/tmp"), "iq_work"))
import xscore_job as X
from mlcodec import gguf_repo as G

BS = {"IQ2_XXS": 66, "IQ2_XS": 74, "IQ2_S": 82, "IQ3_XXS": 98, "IQ3_S": 110, "IQ1_S": 50, "IQ1_M": 56}


def listing(repo):
    files, info = X.ggufs(repo)
    for fn, sz in sorted(files, key=lambda x: x[1]):
        if "mmproj" in fn.lower(): continue
        r = X.Remote(repo, fn, sz)
        if r.tl is None: print("%-50s header not readable" % fn); r.close(); continue
        by = collections.Counter()
        for t in r.tl: by[t[1]] += t[4]
        tot = sum(by.values())
        print("%-50s %7.1f MB | %s" % (fn[-50:], sz / 1e6, ", ".join("%s %.0f %%" % (k, 100 * v / tot) for k, v in by.most_common(5))), flush=True)
        r.close()


def main():
    if sys.argv[1] == "list": return listing(sys.argv[2])
    repo, ff, qf, ty, out = sys.argv[1:6]; files = dict(X.ggufs(repo)[0]); F = X.Remote(repo, ff, files[ff]); Qf = X.Remote(repo, qf, files[qf])
    ft = {(t[0], t[2]): t for t in F.tl}; bs = BS[ty] if ty in BS else G.BLOCK[ty][0]; keep = {}; names = []; cols = []
    for t in sorted(Qf.tl, key=lambda t: -t[4]):
        name, tty, n, off, nb = t[:5]
        if tty != ty or (name, n) not in ft: continue
        r = ft[(name, n)]; wq = G.BLOCK[ty][1] if ty in G.BLOCK else 256; nblk = min(nb // bs, 8192 * 256 // wq)
        rb = nblk * wq * (4 if r[1] == "F32" else 2) if r[1] in G.FLOAT else nblk * wq // G.BLOCK[r[1]][1] * G.BLOCK[r[1]][0]      # a quantised partner: whole blocks
        Qf.need(off, off + nblk * bs); F.need(r[3], r[3] + rb)
        with open(Qf.path, "rb") as f1, open(F.path, "rb") as f2:
            qm = mmap.mmap(f1.fileno(), 0, access=mmap.ACCESS_READ); fm = mmap.mmap(f2.fileno(), 0, access=mmap.ACCESS_READ)
            blk = np.frombuffer(qm, np.uint8, nblk * bs, off).reshape(nblk, bs).copy(); x = G._ref_values(fm, r, 0, nblk * wq).reshape(nblk, wq).copy(); qm.close(); fm.close()
        k = len(names); keep["b%d" % k] = blk; keep["x%d" % k] = x; names.append(name); cols.append(t[5] if len(t) > 5 else 0)
        if len(names) >= 4: break
    F.close(); Qf.close()
    if not names: print("no tensor of type %s with a float partner in %s" % (ty, qf)); return
    np.savez(out, names=np.array(names), ty=np.array(ty), cols=np.array(cols), ref=np.array(ft[(names[0], keep['x0'].size)][1] if (names[0], keep['x0'].size) in ft else '?'), **keep)
    print("saved %s: %s, %d tensors (%s), %.1f MB" % (out, ty, len(names), ", ".join(names), os.path.getsize(out) / 1e6))


if __name__ == "__main__":
    main()
