"""Synthetic records in sao's layout (ra, dec f8 on grids; sp S2; mag i2; pra, pdec f4 with few distinct values):
encode, then decode with the straight-into-records path and with it switched off; same bytes, which path ran, time.
usage: records_check.py [rounds]  (run from the repository root)"""
import os
import statistics as st
import sys
import time

import numpy as np

sys.path.insert(0, os.getcwd())
import mlcodec
from mlcodec import _fdlr, rules

print("package", os.path.dirname(mlcodec.__file__))
rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 30
N = 258997
rng = np.random.default_rng(5)
DT = np.dtype([("ra", "<f8"), ("dec", "<f8"), ("sp", "S2"), ("mag", "<i2"), ("pra", "<f4"), ("pdec", "<f4")])
a = np.zeros(N, DT)
a["ra"] = np.sort(rng.integers(0, 86400000, N)) * (2 * np.pi / 86400000)      # radians from whole milliseconds of time
a["dec"] = rng.integers(-324000000, 324000000, N) * (np.pi / 648000000)        # radians from whole milli-arcseconds
a["sp"] = rng.choice([b"A0", b"B5", b"G2", b"K0", b"M3"], N)
a["mag"] = rng.integers(0, 1500, N)
a["pra"] = (rng.integers(-2000, 2000, N) * 1e-4).astype(np.float32)
a["pdec"] = (rng.integers(-500, 500, N) * 1e-3).astype(np.float32)
data = a.tobytes()
notes = []
b = rules.encode_records(data, DT, 0, threads=1, explain=notes)
for x in notes:
    print("NOTE |", x)
calls = {"apply_into": 0, "lookup_into": 0}
orig = {k: getattr(_fdlr, k) for k in calls}


def counted(k):
    def f(*a, **kw):
        calls[k] += 1
        return orig[k](*a, **kw)
    return f


for k in calls:
    setattr(_fdlr, k, counted(k))
out = rules.decode_records(b, threads=1)
for k in calls:
    setattr(_fdlr, k, orig[k])
print("INTO | exact %s | apply_into calls %d | lookup_into calls %d (the latter also serves byte fields)" % (out == data, calls["apply_into"], calls["lookup_into"]))
real_into = rules._into
t = {"into": [], "column": []}
for r in range(rounds):
    for mode in (("into", "column") if r % 2 == 0 else ("column", "into")):
        rules._into = real_into if mode == "into" else (lambda into, dtype, shape: None)
        t0 = time.perf_counter(); o = rules.decode_records(b, threads=1); t[mode].append(time.perf_counter() - t0)
        assert o == data
rules._into = real_into
mi, mc = st.median(t["into"]) * 1e3, st.median(t["column"]) * 1e3
print("TIME | decode median of %d: into %.2f ms, column + join %.2f ms, %+.2f ms (%+.1f %%)" % (rounds, mi, mc, mi - mc, 100 * (mi / mc - 1)))
