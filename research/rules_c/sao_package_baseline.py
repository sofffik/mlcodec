"""Silesia `sao` through the package as it is (Python front end, mlcodec.rules + mlcodec.ints): the starting point
before the C port. usage: python sao_package_baseline.py path/to/sao   (the 7,251,944-byte Silesia file)
Prints one line per column and the total; checks that the file is rebuilt byte for byte."""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from mlcodec import rules, ints

b = open(sys.argv[1], "rb").read()
dt = np.dtype([("ra", "<f8"), ("dec", "<f8"), ("sp", "S2"), ("mag", "<i2"), ("pra", "<f4"), ("pdec", "<f4")])
r = np.frombuffer(b[28:], dt); N = len(r); tot = 28; out = np.zeros(N, dt); t0 = time.time()
for name in ("ra", "dec", "pra", "pdec"):
    v = np.ascontiguousarray(r[name]); t = time.time(); blob = rules.encode(v, threads=1); te = time.time() - t
    t = time.time(); back = rules.decode(blob, threads=1); td = time.time() - t; out[name] = back; tot += len(blob)
    print("  %-5s %9d bytes = %6.2f bits a record | encode %.2f s, decode %.2f s | %s" % (name, len(blob), 8 * len(blob) / N, te, td, rules.explain(v)[:110]), flush=True)
u, sp_id = np.unique(r["sp"], return_inverse=True); sb = ints.encode(sp_id.astype(np.int32)); tot += len(sb) + 2 * len(u) + 4
out["sp"] = u[ints.decode(sb, np.int32, sp_id.shape)]
mg = np.ascontiguousarray(r["mag"]); mb = ints.encode(mg); tot += len(mb); out["mag"] = ints.decode(mb, mg.dtype, mg.shape)
print("  sp    %9d bytes, mag %9d bytes" % (len(sb) + 2 * len(u) + 4, len(mb)))
print("rebuilt byte for byte:", b[:28] + out.tobytes() == b)
print("TOTAL %d bytes (%.1f s) | lab best-of-three back ends 2,110,072 | OpenZL trained 3,516,649: %+.1f %%" % (tot, time.time() - t0, 100 * (tot / 3516649 - 1)))
