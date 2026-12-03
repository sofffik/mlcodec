"""sao corrections: Gaussian, 1.34 float steps, the same at every magnitude = a chain of about twenty multiplications.
Hypothesis: the file went through programs that convert radians <-> degrees at their boundaries (WCSTools macros
degrad(x) = x*PI/180., raddeg(x) = x*180./PI), k round trips. Share of values reproduced exactly for k = 0..16, for
several starting expressions and macro spellings. usage: python roundtrips.py <sao file>"""
import os, sys, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from mlcodec import rules
b = open(sys.argv[1], "rb").read()
dt = np.dtype([("ra", "<f8"), ("dec", "<f8"), ("sp", "S2"), ("mag", "<i2"), ("pra", "<f4"), ("pdec", "<f4")]); r = np.frombuffer(b[28:], dt); PI = math.pi
v = np.ascontiguousarray(r["ra"]); n = rules.detect(v)["n"]; vo = rules._ordi(v)
h = (n // 3600000).astype(np.float64); m = ((n // 60000) % 60).astype(np.float64); s = (n % 60000) / 1000.0
starts = {"deg = (h+m/60+s/3600)*15": (h + m / 60 + s / 3600) * 15, "deg = h*15+m/4+s/240": h * 15 + m / 4 + s / 240, "hours h+m/60+s/3600, then *15 at the end of each trip": None}
fw = {"x*PI/180": lambda x: x * PI / 180, "x*(PI/180)": lambda x: x * (PI / 180), "x/(180/PI)": lambda x: x / (180 / PI), "x*0.017453292519943295": lambda x: x * 0.017453292519943295}
bk = {"x*180/PI": lambda x: x * 180 / PI, "x*(180/PI)": lambda x: x * (180 / PI), "x/(PI/180)": lambda x: x / (PI / 180), "x*57.29577951308232": lambda x: x * 57.29577951308232}
best = []
for sn, deg0 in starts.items():
    if deg0 is None: continue
    for fn, f in fw.items():
        for bn, g in bk.items():
            x = f(deg0)
            for k in range(17):
                c = vo - rules._ordi(x); best.append((float(np.mean(c == 0)), float(c.std()), k, sn, fn, bn))
                x = f(g(x))
best.sort(reverse=True)
for e, sd, k, sn, fn, bn in best[:8]: print("exact %.4f  spread %.2f steps  %2d round trips  %s | rad = %s | deg = %s" % (e, sd, k, sn, fn, bn))
k0 = [x for x in best if x[2] == 0][0]; print("for comparison, no round trip: exact %.4f, spread %.2f" % (k0[0], k0[1]))
