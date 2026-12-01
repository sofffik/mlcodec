"""Test inputs for the zero / mixed-width wrappers, built from real weights so sizes mean something.
usage: mk_mixed.py <dir with x32_t.bin (16-bit-valued float32) and a true float32 file> <true float32 file> <out dir>"""
import sys, numpy as np
half_f32, true_f32, out = sys.argv[1], sys.argv[2], sys.argv[3]
r = np.random.default_rng(5); N = 3_000_003; ROW = 512
h = np.fromfile(half_f32, np.uint32, N); f = np.fromfile(true_f32, np.uint32, N)
rows = (N + ROW - 1) // ROW
def rowmask(p): return np.repeat(r.random(rows) < p, ROW)[:N]
z = f.copy(); z[rowmask(0.31)] = 0; z.tofile(out + "/mz32.bin")                         # true float32 with 31% of the rows exactly zero (like Adam moments of unused embedding rows)
m = np.where(rowmask(0.37), h, f).astype(np.uint32); m.tofile(out + "/mh32.bin")        # 37% of the rows still 16-bit-valued, the rest true float32
b = m.copy(); b[rowmask(0.2)] = 0; b.tofile(out + "/mzh32.bin")                         # both at once
s = f.copy(); s[r.random(N) < 0.5] = 0; s.tofile(out + "/ms32.bin")                     # half of the values zero at random places (unstructured sparsity)
t16 = (h >> 16).astype(np.uint16); z16 = t16.copy(); z16[rowmask(0.3)] = 0; z16.tofile(out + "/mz16.bin")   # bfloat16 with 30% zero rows
print("mixed test files written:", N, "values each")
