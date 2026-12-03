"""Second half of the post-mortem: the plain form needs its own step, fitted through the origin (the shipped code reuses
the step of the offset fit). Also: how many values does fl(n * step) hit exactly, and does a sexagesimal formula
(hours, minutes, seconds -> radians, as a catalogue converter would compute) hit more?"""
import os, sys, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from mlcodec import rules, ints
b = open(sys.argv[1], "rb").read()
dt = np.dtype([("ra", "<f8"), ("dec", "<f8"), ("sp", "S2"), ("mag", "<i2"), ("pra", "<f4"), ("pdec", "<f4")])
r = np.frombuffer(b[28:], dt); N = len(r); pi = math.pi
def cost(a): return len(ints.encode(np.ascontiguousarray(a).astype(np.int64)))
for name in ("ra", "dec"):
    v = np.ascontiguousarray(r[name]); x = v.astype(np.float64); s = rules.detect(v)["step"]
    for it in range(3):
        n = np.rint(x / s); s = float(x @ n / (n @ n))
    n = np.rint(x / s).astype(np.int64); c = rules._ordi(v) - rules._ordi((n * s).astype(v.dtype))
    nn = np.diff(n, prepend=0) if name == "ra" else n
    print("%-4s through-origin step %.17g: correction max %d, exact %.1f %%, n %d + correction %d bytes = %.2f bits a record" % (name, s, np.abs(c).max(), 100 * np.mean(c == 0), cost(nn), cost(c), 8 * (cost(nn) + cost(c)) / N))
    # sexagesimal candidates
    nf = n.astype(np.float64); a = np.abs(n); sg = np.sign(nf)
    if name == "ra":   # n in ms of time
        h = a // 3600000; m = (a // 60000) % 60; sec = (a % 60000) / 1000.0
        cands = {"(h+m/60+s/3600)*15*pi/180": (h + m / 60.0 + sec / 3600.0) * 15.0 * pi / 180.0,
                 "(h+m/60+s/3600)*(pi/12)": (h + m / 60.0 + sec / 3600.0) * (pi / 12.0),
                 "(h+m/60+s/3600)*15/(180/pi)": (h + m / 60.0 + sec / 3600.0) * 15.0 / (180.0 / pi),
                 "((s/60+m)/60+h)*15*pi/180": ((sec / 60.0 + m) / 60.0 + h) * 15.0 * pi / 180.0,
                 "((s/60+m)/60+h)*(pi/12)": ((sec / 60.0 + m) / 60.0 + h) * (pi / 12.0),
                 "(h*3600+m*60+s)*15/3600*pi/180": (h * 3600.0 + m * 60.0 + sec) * 15.0 / 3600.0 * pi / 180.0,
                 "(h*3600+m*60+s)/3600*15*pi/180": (h * 3600.0 + m * 60.0 + sec) / 3600.0 * 15.0 * pi / 180.0,
                 "n/1000*(pi/43200)": nf / 1000.0 * (pi / 43200.0), "n/(43200e3/pi)": nf / (43200e3 / pi), "n*pi/43200e3": nf * pi / 43200e3,
                 "(h+m/60+s/3600)*15/57.29577951308232": (h + m / 60.0 + sec / 3600.0) * 15.0 / 57.29577951308232,
                 "(h+m/60+s/3600)*15*0.017453292519943295": (h + m / 60.0 + sec / 3600.0) * 15.0 * 0.017453292519943295}
    else:              # n in 0.01 arcsec
        d = a // 360000; m = (a // 6000) % 60; sec = (a % 6000) / 100.0
        cands = {"sg*(d+m/60+s/3600)*pi/180": sg * (d + m / 60.0 + sec / 3600.0) * pi / 180.0,
                 "sg*(d+m/60+s/3600)/(180/pi)": sg * (d + m / 60.0 + sec / 3600.0) / (180.0 / pi),
                 "sg*((s/60+m)/60+d)*pi/180": sg * ((sec / 60.0 + m) / 60.0 + d) * pi / 180.0,
                 "sg*((s/60+m)/60+d)/(180/pi)": sg * ((sec / 60.0 + m) / 60.0 + d) / (180.0 / pi),
                 "sg*(d*3600+m*60+s)/3600*pi/180": sg * (d * 3600.0 + m * 60.0 + sec) / 3600.0 * pi / 180.0,
                 "n/100*(pi/648000)": nf / 100.0 * (pi / 648000.0), "n/(648000e2/pi)": nf / (648000e2 / pi),
                 "sg*(d+m/60+s/3600)*0.017453292519943295": sg * (d + m / 60.0 + sec / 3600.0) * 0.017453292519943295,
                 "sg*(d+m/60+s/3600)/57.29577951308232": sg * (d + m / 60.0 + sec / 3600.0) / 57.29577951308232}
    for k, g in cands.items():
        c2 = rules._ordi(v) - rules._ordi(g.astype(np.float64)); print("      %-44s exact %5.1f %%, max %d, correction %d bytes" % (k, 100 * np.mean(c2 == 0), np.abs(c2).max(), cost(c2)))
