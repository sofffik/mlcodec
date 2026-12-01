"""The whole-number front end (mlcodec.rules) on the real data the finding came from.

ARCO-ERA5 is the public Google Cloud copy of ERA5, the archive the AI-weather models train on: float32 Zarr, one
721x1440 field an hour, stored Blosc-lz4 with shuffle. The study (2026-11-24) found that those float32 values are
exactly `reference + whole number x step` - the 16-bit GRIB packing they came from - and that recovering the whole
numbers took 4.7-8.9 bits a value instead of the 14-26 the archive spends. That front end lived in a script; this
measures the same thing through the package, and prints the study's own figure next to it.

usage: rules_real.py [directory with the Blosc field files]   (default C:/tmp/industry/era5/dl)
Needs numcodecs to undo the archive's Blosc frame. Every round trip is checked bit for bit.
"""
import glob
import lzma
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mlcodec import rules

D = sys.argv[1] if len(sys.argv) > 1 else "C:/tmp/industry/era5/dl"
STUDY = {                                   # bits a value: stored -> study's best (recovered + 2-D predictor + pcodec)
    "2m_temperature": (18.15, 8.01), "mean_sea_level_pressure": (16.70, 6.24),
    "10m_u_component_of_wind": (25.67, 8.85), "total_precipitation": (14.41, 4.98),
}
try:
    import numcodecs
except ImportError:
    print("[SKIP] rules_real: numcodecs is not installed, so the archive's Blosc frames cannot be read")
    raise SystemExit(0)

bl = numcodecs.Blosc()
files = sorted(f for f in glob.glob(os.path.join(D, "*")) if os.path.getsize(f) < 20e6)
if not files:
    print("[SKIP] rules_real: no field files under %s" % D)
    raise SystemExit(0)
print("%-34s %9s | %7s %7s %7s %7s | %s" % ("field", "values", "stored", "xz -6", "ours", "study", "exact"))
tot = {}
for f in files:
    v = np.frombuffer(bl.decode(open(f, "rb").read()), "<f4")
    if v.size % 1440:
        continue
    v = np.ascontiguousarray(v.reshape(-1, 1440))
    name = os.path.basename(f)
    t0 = time.time(); blob = rules.encode(v, level=1); enc = time.time() - t0
    t0 = time.time(); back = rules.decode(blob); dec = time.time() - t0
    ok = np.array_equal(np.ascontiguousarray(back).view(np.uint8), v.view(np.uint8))
    xz = len(lzma.compress(v.tobytes(), preset=6))
    stored = os.path.getsize(f)
    b = lambda n: 8.0 * n / v.size
    var = name.rsplit(".", 1)[0]
    st = STUDY.get(var)
    print("%-34s %9d | %7.2f %7.2f %7.2f %7s | %s  (%.0f MB/s in, %.0f MB/s out)"
          % (name, v.size, b(stored), b(xz), b(len(blob)), ("%.2f" % st[1]) if st else "-", "YES" if ok else "NO",
             v.nbytes / 1e6 / max(enc, 1e-9), v.nbytes / 1e6 / max(dec, 1e-9)))
    if not ok:
        raise SystemExit("rules_real: %s did NOT rebuild exactly - stop and fix that first" % name)
    t = tot.setdefault(var, [0, 0, 0, 0])
    t[0] += v.size; t[1] += stored; t[2] += xz; t[3] += len(blob)
print()
print("%-34s %9s | %7s %7s %7s %7s" % ("variable, all its fields", "values", "stored", "xz -6", "ours", "study"))
for var, (n, s, x, o) in sorted(tot.items()):
    st = STUDY.get(var)
    print("%-34s %9d | %7.2f %7.2f %7.2f %7s   ours vs stored %+.1f %%, vs xz %+.1f %%"
          % (var, n, 8.0 * s / n, 8.0 * x / n, 8.0 * o / n, ("%.2f" % st[1]) if st else "-",
             100.0 * (o / s - 1), 100.0 * (o / x - 1)))
