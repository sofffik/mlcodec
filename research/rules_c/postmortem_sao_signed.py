"""Post-mortem of the failed baseline prediction (2,378,704 against a predicted 2.15-2.35 MB): is the cause the
`0 <= n0.min()` condition in rules.detect, which refuses the plain form value = n * step for a signed column?"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from mlcodec import rules, ints
b = open(sys.argv[1], "rb").read()
dt = np.dtype([("ra", "<f8"), ("dec", "<f8"), ("sp", "S2"), ("mag", "<i2"), ("pra", "<f4"), ("pdec", "<f4")])
r = np.frombuffer(b[28:], dt); N = len(r)
for name in ("dec", "pra", "pdec"):
    v = np.ascontiguousarray(r[name]); d = rules.detect(v); s = d["step"]; x = v.astype(np.float64)
    n = np.rint(x / s).astype(np.int64); pred = (n * s).astype(v.dtype); c = rules._ordi(v) - rules._ordi(pred)
    a = len(ints.encode(n.astype(np.int32))) ; cb = len(ints.encode(c.astype(np.int32)))
    oc = len(ints.encode(d["corr"].astype(np.int64)))
    print("%-5s offset form (as shipped): correction max %d, %d bytes | plain signed form: n %d..%d, correction max %d, nonzero %.1f %%; n %d + correction %d = %d bytes = %.2f bits a record"
          % (name, np.abs(d["corr"]).max(), oc, n.min(), n.max(), np.abs(c).max(), 100 * np.mean(c != 0), a, cb, a + cb, 8 * (a + cb) / N))
