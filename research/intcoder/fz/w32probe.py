"""matrix-made Q4_0 / Q5_0 / Q5_1 / Q4_1 (real, mradermacher i1 vs upstream float, the repository's matrix): law and codes from ggml's matrix search"""
import numpy as np
from mlcodec import _ggufq as C
IM = np.load("C:/tmp/iqdata/imatrix_coder05.npz")
for ty in ("Q4_0", "Q5_0", "Q5_1", "Q4_1"):
    z = np.load("C:/tmp/iqdata/K_%s.npz" % ty); bs = C.info(ty)[0]; X = []; Q = []; B = []; S = {}
    for k in range(len(z["names"])):
        name = str(z["names"][k]); cols = int(z["cols"][k]); rows = z["x%d" % k].size // cols; nb = rows * cols // 32
        if name not in IM.files or len(IM[name]) != cols: continue
        x = np.ascontiguousarray(z["x%d" % k].reshape(-1)[:rows * cols]); X.append(x.reshape(nb, 32)); B.append(z["b%d" % k][:nb]); Q.append(IM[name].astype(np.float32)[np.arange(rows * cols) % cols].reshape(nb, 32))
        S[len(X) - 1] = (x.reshape(rows, cols), cols, nb)
    x = np.ascontiguousarray(np.concatenate(X)); blk = np.ascontiguousarray(np.concatenate(B)); q = np.ascontiguousarray(np.concatenate(Q)); act = C.lawget(ty, blk); n = len(x)
    row = ["plain law %.2f %%, plain codes %.3f %%" % (100.0 * (C.lawpred(ty, x, 8) == act).all(1).mean(), 100.0 * C.encode(ty, blk, x, 8)[1] / (n * 32))]
    for label, fz in (("no fusion", 0), ("mask A", C.FZ_GCC), ("mask B", C.FZ_GCC_B)):
        sig = np.concatenate([C.rowsig(S[i][0], fz)[np.arange(S[i][2]) * 32 // S[i][1]] for i in sorted(S)])
        pr = C.lawpred_w32(ty, x, q, sig, 8, fz)[0]; res, zeros = C.encode_w32(ty, blk, x, q, sig, 8, fz)
        out = np.zeros_like(blk); C.lawput(ty, out, act); C.decode_w32(ty, out, x, q, sig, res, 8, fz)
        row.append("%s: law exact %.3f %%, codes exact %.4f %%, round trip %s" % (label, 100.0 * (pr == act).all(1).mean(), 100.0 * zeros / (n * 32), np.array_equal(out, blk)))
    print("W32 %s (%d blocks) | " % (ty, n) + " | ".join(row), flush=True)
