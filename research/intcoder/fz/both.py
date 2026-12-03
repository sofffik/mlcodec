import numpy as np
from mlcodec import _ggufq as C
def load(pre, imp, ty):
    z = np.load("%s%s.npz" % (pre, ty)); IM = np.load(imp); X = []; Q = []; A = []
    for k in range(4):
        name = str(z["names"][k]); cols = int(z["cols"][k])
        if name not in IM.files or len(IM[name]) != cols: continue
        blk = np.ascontiguousarray(z["b%d" % k]); n = len(blk); X.append(np.ascontiguousarray(z["x%d" % k])); Q.append(IM[name].astype(np.float32)[np.arange(n * 256) % cols].reshape(n, 256)); A.append(C.lawget(ty, blk))
    return np.ascontiguousarray(np.concatenate(X)), np.ascontiguousarray(np.concatenate(Q)), np.concatenate(A)
m2 = C.FZ_GCC & ~(1 << 2)
for ty in ("Q4_K", "Q5_K", "Q6_K", "Q3_K"):
    row = []
    for who, pre, imp in (("mradermacher", "C:/tmp/iqdata/K_", "C:/tmp/iqdata/imatrix_coder05.npz"), ("bartowski", "C:/tmp/iqdata/B_", "C:/tmp/iqdata/imatrix_bart15.npz")):
        x, q, act = load(pre, imp, ty)
        for label, m in (("mask A", C.FZ_GCC), ("mask A without site 2", m2)):
            pr = C.lawpred_w(ty, x, q, threads=8, fz=m)[0]; row.append("%s, %s: %.3f %% of %d blocks" % (who, label, 100.0 * int((pr == act).all(1).sum()) / len(x), len(x)))
    print("BOTH %s | " % ty + " | ".join(row), flush=True)
print("mask without site 2 =", hex(m2))
