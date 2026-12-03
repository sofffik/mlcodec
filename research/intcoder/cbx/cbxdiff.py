import ctypes, os, sys
import numpy as np
from mlcodec import _ggufq as C
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cbxrun.py")).read().split("G = (1 << 13) - 1")[0])
G = (1 << 13) - 1
for ty in ("IQ3_S", "IQ2_S", "IQ3_XXS"):
    L.gq_cbx_prepare(TID[ty]); x, act, q = load("C:/tmp/iqdata/M_%s.npz" % ty, "C:/tmp/iqdata/imatrix_coder05.npz"); o = run(ty, x, q, C.FZ_GCC, G); bad = np.flatnonzero(~(o == act).all(1))
    for bi in bad[:6]:
        pos = np.flatnonzero(o[bi] != act[bi]); print("DIF %s block %d: bytes differing %s | stored %s | ours %s" % (ty, bi, list(pos), list(act[bi, pos]), list(o[bi, pos])))
        if ty == "IQ3_S":
            for p_ in pos[(pos >= 74) & (pos < 106)]:
                bits = act[bi, p_] ^ o[bi, p_]; w0 = (p_ - 74) * 8; print("DIF    sign byte %d: bits differing %s, x there %s, sub-block max|x| %.3g" % (p_, bin(bits), [float(x[bi, w0 + j]) for j in range(8) if bits >> j & 1], np.abs(x[bi, (w0 // 32) * 32:(w0 // 32) * 32 + 32]).max()))
        if ty == "IQ2_S":
            for p_ in pos[(pos >= 34) & (pos < 66)]:
                bits = act[bi, p_] ^ o[bi, p_]; w0 = (p_ - 34) * 8; print("DIF    sign byte %d: bits differing %s, x there %s, sub-block max|x| %.3g" % (p_, bin(bits), [float(x[bi, w0 + j]) for j in range(8) if bits >> j & 1], np.abs(x[bi, (w0 // 16) * 16:(w0 // 16) * 16 + 16]).max()))
