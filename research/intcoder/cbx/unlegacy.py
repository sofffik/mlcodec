"""unsloth: do the misses go away if the matrix values passed through the legacy file format (value * ncall stored, / ncall on reading)?"""
import numpy as np
from gguf import GGUFReader
from mlcodec import _ggufq as C
r = GGUFReader("C:/tmp/iqdata/imx_un/imatrix.gguf"); S = {t.name[:-8]: np.array(t.data, np.float32).reshape(-1) for t in r.tensors if t.name.endswith(".in_sum2")}; CN = {t.name[:-7]: float(np.array(t.data).reshape(-1)[0]) for t in r.tensors if t.name.endswith(".counts")}
f = np.float32
def variants(name):
    s = S[name]; c = f(CN[name]); v = s / c; out = {"sum / count (the reader)": v}
    for nc in (80, 81, 79, 160):
        out["(sum / count * %d) / %d" % (nc, nc)] = (v * f(nc)) / f(nc)
    out["sum * (1 / count)"] = s * (f(1) / c)
    out["double division, rounded"] = (s.astype(np.float64) / np.float64(c)).astype(f)
    out["sum / count, count as chunks*size (901120)"] = s / f(901120)
    return out
for ty in ("IQ2_S", "IQ3_XXS"):
    z = np.load("C:/tmp/iqdata/%s.npz" % ty); res = {}
    for k in range(len(z["names"])):
        name = str(z["names"][k]); x = z["x%d" % k]; act = z["b%d" % k]; nb = len(act)
        for label, v in variants(name).items():
            q = np.ascontiguousarray(v[np.arange(nb * 256) % v.size].reshape(nb, 256)); p = C.requant(ty, x[:nb], q, None, 0, 0); res[label] = res.get(label, 0) + int((~(p == act).all(1)).sum())
    print("LEG %s: " % ty + " | ".join("%s: %d missed" % kv for kv in res.items()), flush=True)
