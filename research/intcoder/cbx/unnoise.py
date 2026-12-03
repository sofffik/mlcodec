"""unsloth's missed codebook blocks: are they the near-ties that a tiny change of the importance matrix flips?
For each type: our output with the shipped matrix (p0); then the matrix times (1 + eps * N(0,1)) per column, several
seeds and eps. Counts: blocks changed against p0 (the sensitivity), and how many of the FILE's missed blocks are
reproduced byte-for-byte by some perturbed run. Control: 5 blocks of the file with one bit flipped - never reproduced
if the test means anything. The same with the FLOAT perturbed per weight, to tell the two inputs apart.
usage: unnoise.py [eps ...]"""
import sys, time
import numpy as np
from mlcodec import _ggufq as C

IM = np.load("C:/tmp/iqdata/imatrix_un.npz"); EPS = [float(e) for e in sys.argv[1:]] or [3e-6, 1e-5, 3e-5]; SEEDS = 4
for ty in ("IQ2_XXS", "IQ3_XXS", "IQ3_S", "IQ2_S"):
    z = np.load("C:/tmp/iqdata/%s.npz" % ty); X = []; B = []; QC = []
    for k in range(len(z["names"])):
        name = str(z["names"][k]); cols = int(IM[name].size); rows = z["x%d" % k].size // cols; nb = rows * cols // 256
        X.append(z["x%d" % k].reshape(-1)[:nb * 256].reshape(nb, 256)); B.append(z["b%d" % k][:nb]); QC.append((name, cols, nb))
    x = np.ascontiguousarray(np.concatenate(X), np.float32); act = np.concatenate(B)
    def qmat(noise):
        out = []
        for name, cols, nb in QC:
            v = IM[name].astype(np.float32); v = (v * (1 + noise(v.size))).astype(np.float32) if noise else v
            out.append(v[np.arange(nb * 256) % cols].reshape(nb, 256))
        return np.ascontiguousarray(np.concatenate(out), np.float32)
    t = time.time(); q0 = qmat(None); p0 = C.requant(ty, x, q0, None, 0, 0); miss = ~(p0 == act).all(1); nm = int(miss.sum())
    rng = np.random.default_rng(7); tam = act.copy(); ti = rng.choice(np.flatnonzero(~miss), 5, replace=False)
    for i in ti: tam[i, 2 + rng.integers(0, act.shape[1] - 2)] ^= np.uint8(1 << int(rng.integers(0, 8)))
    print("UN %s: %d blocks, %d missed with the shipped matrix (%.0f s a run)" % (ty, len(x), nm, time.time() - t), flush=True)
    for what in ("matrix", "float"):
        for eps in EPS:
            got = np.zeros(len(x), bool); changed = []; tamhit = 0
            for s in range(SEEDS):
                r = np.random.default_rng(1000 * s + 17)
                if what == "matrix": p = C.requant(ty, x, qmat(lambda n: (eps * r.standard_normal(n)).astype(np.float32)), None, 0, 0)
                else: p = C.requant(ty, (x * (1 + eps * r.standard_normal(x.shape))).astype(np.float32), q0, None, 0, 0)
                ch = ~(p == p0).all(1); changed.append(int(ch.sum())); got |= (p == act).all(1) & miss; tamhit += int((p[ti] == tam[ti]).all(1).sum())
            print("UN   %-6s eps %.0e: blocks changed against our output %s (observed misses %d) | file's missed blocks reproduced by some run: %d of %d (%.0f %%) | tampered blocks reproduced: %d of 5"
                  % (what, eps, changed, nm, int(got.sum()), nm, 100.0 * got.sum() / max(nm, 1), tamhit), flush=True)
