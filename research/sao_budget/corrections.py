"""Silesia sao: are the rounding corrections (4.87 bits a record, 7.4 % of our file) noise, or a function we can repeat?
1. conditional entropy of the correction given parts of the whole number, against the same with the corrections shuffled;
2. a search over ways a converter could have computed radians from hours / minutes / seconds: share of values hit exactly.
usage: python corrections.py <sao file>"""
import os, sys, math, itertools
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from mlcodec import rules
b = open(sys.argv[1], "rb").read()
dt = np.dtype([("ra", "<f8"), ("dec", "<f8"), ("sp", "S2"), ("mag", "<i2"), ("pra", "<f4"), ("pdec", "<f4")]); r = np.frombuffer(b[28:], dt); N = len(r); rng = np.random.default_rng(1)
def H(*cols):
    k = np.zeros(len(cols[0]), np.int64)
    for c in cols:
        u, inv = np.unique(c, return_inverse=True); k = k * (u.size + 1) + inv
    _, cnt = np.unique(k, return_counts=True); p = cnt / cnt.sum(); return float(-(p * np.log2(p)).sum())
for f in ("ra", "dec"):
    d = rules.detect(np.ascontiguousarray(r[f])); c = d["corr"]; n = np.abs(d["n"]); sh = rng.permutation(c)
    unit = 1000 if f == "ra" else 100
    for name, key in (("the seconds part (n mod %d)" % (60 * unit), n % (60 * unit)), ("minutes", (n // (60 * unit)) % 60), ("hours or degrees", n // (3600 * unit)), ("n mod 1024", n % 1024), ("the float exponent of the value", np.frexp(np.asarray(r[f], np.float64))[1])):
        print("%-3s correction, %.3f bits: given %-34s %.3f (shuffled corrections: %.3f)" % (f, H(c), name, H(c, key) - H(key), H(sh, key) - H(key)))
PI = math.pi; v = np.ascontiguousarray(r["ra"]); d = rules.detect(v); n = d["n"]; vo = rules._ordi(v)
h = (n // 3600000).astype(np.float64); m = ((n // 60000) % 60).astype(np.float64); s = (n % 60000) / 1000.0; ms = (n % 60000).astype(np.float64); nf = n.astype(np.float64)
hours = {"h+m/60+s/3600": h + m / 60 + s / 3600, "h+(m/60+s/3600)": h + (m / 60 + s / 3600), "h+(m+s/60)/60": h + (m + s / 60) / 60, "(h*60+m+s/60)/60": (h * 60 + m + s / 60) / 60, "(h*3600+m*60+s)/3600": (h * 3600 + m * 60 + s) / 3600,
         "((h*60+m)*60+s)/3600": ((h * 60 + m) * 60 + s) / 3600, "s/3600+m/60+h": s / 3600 + m / 60 + h, "n/3600000": nf / 3600000, "n/1000/3600": nf / 1000 / 3600, "h+m/60+ms/3600000": h + m / 60 + ms / 3600000,
         "(h+m/60)+s*(1/3600)": (h + m / 60) + s * (1 / 3600), "h+m*(1/60)+s*(1/3600)": h + m * (1 / 60) + s * (1 / 3600)}
rad = {"*15*pi/180": lambda x: x * 15 * PI / 180, "*15*(pi/180)": lambda x: x * 15 * (PI / 180), "*(pi/12)": lambda x: x * (PI / 12), "*pi/12": lambda x: x * PI / 12, "/(12/pi)": lambda x: x / (12 / PI), "*15/(180/pi)": lambda x: x * 15 / (180 / PI),
       "*15/57.29577951308232": lambda x: x * 15 / 57.29577951308232, "*(15*pi/180)": lambda x: x * (15 * PI / 180), "/12*pi": lambda x: x / 12 * PI, "*15/180*pi": lambda x: x * 15 / 180 * PI, "*(15/180)*pi": lambda x: x * (15 / 180) * PI,
       "*0.2617993877991494": lambda x: x * 0.2617993877991494, "*15*0.017453292519943295": lambda x: x * 15 * 0.017453292519943295, "*15*(atan(1)/45)": lambda x: x * 15 * (math.atan(1) / 45), "*(2*pi)/24": lambda x: x * (2 * PI) / 24, "/24*(2*pi)": lambda x: x / 24 * (2 * PI)}
res = []
for (hn, hv), (rn, rf) in itertools.product(hours.items(), rad.items()):
    c = vo - rules._ordi(rf(hv)); res.append((float(np.mean(c == 0)), int(np.abs(c).max()), hn + " " + rn))
res.sort(reverse=True)
print("right ascension, %d ways to compute radians from h m s; exact share, largest miss in float steps:" % len(res))
for e, mx, name in res[:6]: print("   %.4f  max %d   %s" % (e, mx, name))
print("   ... the worst: %.4f %s" % (res[-1][0], res[-1][2]))
