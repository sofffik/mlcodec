"""unsloth: does a different constant factor on the importance matrix reproduce the file? (PREDICTION_imxlaw.md)
usage: unscale.py <imatrix gguf file>"""
import sys
import numpy as np
from mlcodec import _ggufq as C
from mlcodec.gguf_parse import parse
b = open(sys.argv[1], "rb").read(); g = parse(b); S = {}; N = {}
for t in g["tensors"]:
    if t[0].endswith(".in_sum2"): S[t[0][:-8]] = np.frombuffer(b, "<f4", t[2], t[3]).copy()
    if t[0].endswith(".counts"): N[t[0][:-7]] = float(np.frombuffer(b, "<f4", t[2], t[3])[0])
FORMS = {"sum / 907601 (float32, ours)": lambda s, c: (s / np.float32(c)).astype(np.float32),
         "sum / 901120": lambda s, c: (s / np.float32(901120)).astype(np.float32),
         "sum / 80": lambda s, c: (s / np.float32(80)).astype(np.float32),
         "sum / 11264": lambda s, c: (s / np.float32(11264)).astype(np.float32),
         "sum (no division)": lambda s, c: s.astype(np.float32),
         "sum / count in double": lambda s, c: (s.astype(np.float64) / c).astype(np.float32),
         "sum * float32(1 / count)": lambda s, c: (s * np.float32(1.0 / c)).astype(np.float32),
         "sum / (count / 80) / 80": lambda s, c: ((s / np.float32(c / 80)) / np.float32(80)).astype(np.float32)}
for ty in ("IQ2_S", "IQ3_XXS", "IQ3_S", "IQ2_XXS"):
    z = np.load("C:/tmp/iqdata/%s.npz" % ty); X = []; B = []; NM = []
    for k in range(len(z["names"])):
        name = str(z["names"][k]); cols = S[name].size; nb = z["x%d" % k].size // 256
        X.append(z["x%d" % k].reshape(-1)[:nb * 256].reshape(nb, 256)); B.append(z["b%d" % k][:nb]); NM.append((name, cols, nb))
    x = np.ascontiguousarray(np.concatenate(X), np.float32); act = np.concatenate(B); res = []
    for lab, f in FORMS.items():
        q = np.ascontiguousarray(np.concatenate([f(S[n], N[n])[np.arange(nb * 256) % cols].reshape(nb, 256) for n, cols, nb in NM]), np.float32)
        best = min(int((~(C.requant(ty, x, q, None, fz, gz) == act).all(1)).sum()) for fz, gz in C.CBX_TRY); res.append("%s %d" % (lab, best))
    print("US %-8s %d blocks | missed: %s" % (ty, len(x), " | ".join(res)), flush=True)
