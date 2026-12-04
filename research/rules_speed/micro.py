"""Micro-benchmark of fdlr_unrank / fdlr_apply (and later the *_into variants), old vs new library, on synthetic data
of sao's size: identical output bytes first, then the median time of many interleaved calls.
usage: micro.py <old lib> <new lib> [rounds]"""
import ctypes
import statistics as st
import sys
import time

import numpy as np

P, Z = ctypes.c_void_p, ctypes.c_size_t
N = 258997
rng = np.random.default_rng(1)


def load(path):
    L = ctypes.CDLL(path)
    L.fdlr_unrank.restype = ctypes.c_int
    L.fdlr_unrank.argtypes = [P, Z, P, Z, ctypes.c_int, P]
    L.fdlr_apply.restype = ctypes.c_int
    L.fdlr_apply.argtypes = [P, Z, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int, P, Z, ctypes.c_int, ctypes.c_int64, P]
    return L


libs = {"old": load(sys.argv[1]), "new": load(sys.argv[2])}
rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 200
warm = len(sys.argv) > 4 and sys.argv[4] == "warm"   # reuse one touched output buffer: compute only

cases = {}
for dt, nd in ((np.float64, 60000), (np.float32, 3000)):
    dic = np.sort(rng.standard_normal(nd)).astype(dt)
    rk = rng.integers(0, nd, N).astype(np.int64)
    cases["unrank f%d nd=%d" % (8 * np.dtype(dt).itemsize, nd)] = ("unrank", rk, dic, dt)
for dt in (np.float64, np.float32):
    for form in (0, 1):
        for lev in (0, 1):
            nn = rng.integers(0, 1 << 20, N).astype(np.int64)
            corr = rng.integers(-3, 4, (1 << 20) if lev else N).astype(np.int64)
            cases["apply f%d form%d lev%d" % (8 * np.dtype(dt).itemsize, form, lev)] = ("apply", nn, corr, dt, form, lev)


def run(L, c, out):
    if c[0] == "unrank":
        _, rk, dic, dt = c
        return L.fdlr_unrank(rk.ctypes.data, rk.size, dic.ctypes.data, dic.size, dic.itemsize, out.ctypes.data)
    _, nn, corr, dt, form, lev = c
    return L.fdlr_apply(nn.ctypes.data, nn.size, 12.5, 7.27e-8, form, np.dtype(dt).itemsize, corr.ctypes.data, corr.size, lev, 0, out.ctypes.data)


for name, c in cases.items():
    dt = c[3]
    outs = {}
    for k, L in libs.items():
        outs[k] = np.empty(N, dt)
        assert run(L, c, outs[k]) == 0
    same = outs["old"].tobytes() == outs["new"].tobytes()
    t = {k: [] for k in libs}
    for r in range(rounds):
        for k in (("old", "new") if r % 2 == 0 else ("new", "old")):
            out = outs[k] if warm else np.empty(N, dt)   # fresh column each call, as in the decoder (first touch included)
            t0 = time.perf_counter_ns(); run(libs[k], c, out); t[k].append(time.perf_counter_ns() - t0)
    mo, mn = st.median(t["old"]) / 1e6, st.median(t["new"]) / 1e6
    print("MICRO%s | %-24s | bytes %s | old %.3f ms | new %.3f ms | %+.0f %%" % (" warm" if warm else "", name, "same" if same else "DIFFER", mo, mn, 100 * (mn / mo - 1)))
