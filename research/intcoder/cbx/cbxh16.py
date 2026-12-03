import ctypes, os, sys, time
import numpy as np
from mlcodec import _ggufq as C
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cbxrun.py")).read().split("G = (1 << 13) - 1")[0])
G = (1 << 13) - 1
for ty in ("IQ2_XXS", "IQ3_XXS", "IQ2_S", "IQ3_S"):
    L.gq_cbx_prepare(TID[ty]); x, act, q = load("C:/tmp/iqdata/M_%s.npz" % ty, "C:/tmp/iqdata/imatrix_coder05.npz")
    with np.errstate(over="ignore"): xh = np.ascontiguousarray(x.astype(np.float16).astype(np.float32))
    o = run(ty, x, q, C.FZ_GCC, G); oh = run(ty, xh, q, C.FZ_GCC, G); o0 = run(ty, xh, q, 0, 0)
    print("H16 %-8s %d blocks | reference as is: %d blocks missed | reference through fp16: %d missed (%.4f %% exact) | fp16, no fusion: %d missed | weights changed by fp16: %.3f %%" % (ty, len(x), (~(o == act).all(1)).sum(), (~(oh == act).all(1)).sum(), 100.0 * (oh == act).all(1).mean(), (~(o0 == act).all(1)).sum(), 100.0 * (x != xh).mean()), flush=True)
