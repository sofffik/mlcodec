"""Silesia sao, bits a record by stream: ours (integer coder), pcodec, and ideal code lengths.
usage: python budget.py <sao file>
Ideal figures: order-0 entropy of each stream; for right ascension the entropy of the gap to the previous star inside
its declination zone; for the pair (RA, Dec) the code length of an unordered SET of points drawn uniformly in each zone
(what the file order can be worth at most)."""
import os, sys, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from mlcodec import rules, ints
from pcodec import standalone, ChunkConfig, ModeSpec

b = open(sys.argv[1], "rb").read()
dt = np.dtype([("ra", "<f8"), ("dec", "<f8"), ("sp", "S2"), ("mag", "<i2"), ("pra", "<f4"), ("pdec", "<f4")]); r = np.frombuffer(b[28:], dt); N = len(r)
def H(x):
    _, c = np.unique(x, return_counts=True); p = c / c.sum(); return float(-(p * np.log2(p)).sum())
def fd(x): return 8 * len(ints.encode(np.ascontiguousarray(x).astype(np.int64))) / N
def pc(x, lvl=12): return 8 * len(standalone.simple_compress(np.ascontiguousarray(x).astype(np.int64), ChunkConfig(compression_level=lvl))) / N
R = {f: rules.detect(np.ascontiguousarray(r[f])) for f in ("ra", "dec", "pra", "pdec")}
ra, dec = R["ra"]["n"], R["dec"]["n"]
# ---- is the file order a sort?
asc = ra[1:] >= ra[:-1]; brk = np.flatnonzero(~asc) + 1
print("records %d | RA ascending between neighbours on %.4f of them; %d places where it drops" % (N, asc.mean(), brk.size))
zones = np.split(np.arange(N), brk); print("runs of ascending RA: %d; the %d longest hold %d records" % (len(zones), 18, sum(sorted((len(z) for z in zones), reverse=True)[:18])))
zb = [(len(z), dec[z].min() * 0.01 / 3600, dec[z].max() * 0.01 / 3600) for z in zones if len(z) > 1000]
print("declination span of the long runs, degrees:", " ".join("%.1f..%.1f" % (lo, hi) for _, lo, hi in zb))
# ---- ideal code lengths
tot_set = 0.0; tot_gap = 0.0; tot_dec = 0.0
for z in zones:
    n = len(z); 
    if n < 2: tot_set += 27 + 25; tot_gap += 27; tot_dec += 25; continue
    wra = 86_400_000; wdec = int(dec[z].max() - dec[z].min()) + 1
    tot_set += n * math.log2(wra) + n * math.log2(wdec) - (math.lgamma(n + 1) / math.log(2))        # a set of n points in the zone's box
    g = np.diff(ra[z], prepend=0); tot_gap += n * math.log2(math.e * max(g.mean(), 1))               # geometric gaps
    tot_dec += n * math.log2(wdec)
print("IDEAL, bits a record: unordered set of points uniform in each zone %.2f | = RA gaps (geometric) %.2f + Dec uniform in its zone %.2f" % (tot_set / N, tot_gap / N, tot_dec / N))
# ---- what is spent
zone_id = np.zeros(N, np.int64); zone_id[brk] = 1; zone_id = np.cumsum(zone_id)
dra = np.diff(ra, prepend=0); zmin = np.array([dec[z].min() for z in zones])[zone_id]
rows = [("RA whole numbers (difference to the previous star)", dra, None), ("RA rounding correction", R["ra"]["corr"], None), ("Dec whole numbers", dec, None), ("Dec whole numbers minus the zone's lowest", dec - zmin, None), ("Dec rounding correction", R["dec"]["corr"], None),
        ("proper motion RA whole numbers", R["pra"]["n"], None), ("proper motion RA correction (per %s)" % ("level" if R["pra"]["levels"] else "value"), R["pra"]["corr"], None),
        ("proper motion Dec whole numbers", R["pdec"]["n"], None), ("proper motion Dec correction", R["pdec"]["corr"], None), ("magnitude", r["mag"].astype(np.int64), None), ("magnitude / 10", r["mag"].astype(np.int64) // 10, None),
        ("spectral type (dictionary number)", np.unique(r["sp"], return_inverse=True)[1], None)]
print("%-52s %9s %9s %9s %9s" % ("stream", "ours", "pcodec12", "order-0", "values")); tot = {"ours": 0, "pco": 0, "h": 0}
for name, x, _ in rows:
    x = np.ascontiguousarray(x); k = x.size / N; o = fd(x); p = pc(x); h = H(x) * k
    print("%-52s %9.3f %9.3f %9.3f %9d" % (name, o, p, h, x.size))
print("mag given spectral type (conditional entropy) %.3f | spectral type given mag/10 %.3f | pmRA given pmDec %.3f (order-0 %.3f)" % (
    H(np.stack([r["mag"].astype(np.int64), np.unique(r["sp"], return_inverse=True)[1]], 1)) - H(np.unique(r["sp"], return_inverse=True)[1]),
    H(np.stack([r["mag"].astype(np.int64) // 10, np.unique(r["sp"], return_inverse=True)[1]], 1)) - H(r["mag"].astype(np.int64) // 10),
    H(np.stack([R["pra"]["n"], R["pdec"]["n"]], 1)) - H(R["pdec"]["n"]), H(R["pra"]["n"])))
# ---- the corrections: noise, or a function of something?
for f in ("ra", "dec"):
    c = R[f]["corr"]; n = R[f]["n"]
    print("%s correction: range %d..%d, order-0 %.3f bits; given the previous correction %.3f; given n mod 60000 class (1000 classes) %.3f; given |n| magnitude class %.3f; correlation with the other coordinate's correction %.3f"
          % (f, c.min(), c.max(), H(c), H(np.stack([c[1:], c[:-1]], 1)) - H(c[:-1]), H(np.stack([c, (np.abs(n) % 60000) // 60], 1)) - H((np.abs(n) % 60000) // 60), H(np.stack([c, np.log2(np.abs(n) + 1).astype(int)], 1)) - H(np.log2(np.abs(n) + 1).astype(int)),
             float(np.corrcoef(R["ra"]["corr"], R["dec"]["corr"])[0, 1])))
