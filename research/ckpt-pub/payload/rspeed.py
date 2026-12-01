import ctypes, sys, time, numpy as np
lib = ctypes.CDLL(sys.argv[1]); n = 20_000_000; r = np.random.default_rng(1); P = ctypes.c_void_p
w, m, g = [(r.standard_normal(n) * s).astype(np.float32) for s in (0.02, 1e-4, 1e-3)]; v = (r.random(n) * 1e-7).astype(np.float32)
o = [np.empty(n, np.float32) for _ in range(3)]; sc = np.array([3e-5, .9, .1, .95, .05, 1e-8, .3, .003]); sf = sc.astype(np.float32)
f = lib.mlr_adamw_fused32; f.argtypes = [ctypes.c_size_t] + [P] * 8; ts = []
for _ in range(5): t0 = time.perf_counter(); f(n, w.ctypes.data, m.ctypes.data, v.ctypes.data, g.ctypes.data, sf.ctypes.data, *[x.ctypes.data for x in o]); ts.append(time.perf_counter() - t0)
print("%.1f" % (1e9 * min(ts) / n), end="")
