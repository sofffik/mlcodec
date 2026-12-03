"""Check that came out of the Dict post-mortem: is the linear rule needed at all on a packed field, or does a
value-ordered dictionary do the same? Each float is replaced by its RANK among the sorted distinct values; the ranks go
to the same integer coder (2-D), the sorted dictionary is coded as differences of the floats' ordered bit patterns.
Prediction written before the run (2026-12-03 12:55): ranks + dictionary land within 0.2 bit of the rule coder.
usage: python rank_transform_check.py <folder of ERA5 chunks>"""
import os, sys
import numpy as np, numcodecs
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from mlcodec import rules, ints
for f in sorted(x for x in os.listdir(sys.argv[1]) if x.endswith(".1000000") and ".L" not in x):
    v = np.frombuffer(numcodecs.Blosc().decode(open(os.path.join(sys.argv[1], f), "rb").read()), "<f4").reshape(721, 1440); N = v.size
    ours = len(rules.encode(v)); r = rules.detect(v)
    u, inv = np.unique(v.ravel(), return_inverse=True)
    rk = len(ints.encode(inv.astype(np.int32).reshape(721, 1440)))
    dic = len(ints.encode(np.diff(rules._ordi(u), prepend=0)))
    back = u[ints.decode(ints.encode(inv.astype(np.int32).reshape(721, 1440)), np.int32, (721, 1440))]
    print("%-26s rule coder %.3f bits | ranks %.3f + sorted dictionary %.3f = %.3f (%+.1f %%) | %d distinct of %d levels | exact %s"
          % (f.split(".")[0], 8 * ours / N, 8 * rk / N, 8 * dic / N, 8 * (rk + dic) / N, 100 * ((rk + dic) / ours - 1), u.size, r["corr"].size, back.tobytes() == v.tobytes()), flush=True)
