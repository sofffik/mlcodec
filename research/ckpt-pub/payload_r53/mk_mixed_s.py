"""Inputs with exact zeros and mixed widths. usage: mk_mixed_s.py <true float32 file> <16-bit-valued float32 file> <prefix> <values>
Writes <prefix>z32.bin (31% zero rows), h32 (37% of rows 16-bit-valued), zh32 (both), s32 (half of the values zero at
random places), z16 (bfloat16 with 30% zero rows), plus r32 / r16: an "earlier" version to use as a reference."""
import sys, numpy as np
ft, fh, pre, N = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
r = np.random.default_rng(5); ROW = 512; rows = (N + ROW - 1) // ROW
f = np.resize(np.fromfile(ft, np.uint32), N); h = np.resize(np.fromfile(fh, np.uint32), N)
def rowmask(p): return np.repeat(r.random(rows) < p, ROW)[:N]
z = f.copy(); z[rowmask(0.31)] = 0; z.tofile(pre + "z32.bin")
m = np.where(rowmask(0.37), h, f).astype(np.uint32); m.tofile(pre + "h32.bin")
b = m.copy(); b[rowmask(0.2)] = 0; b.tofile(pre + "zh32.bin")
s = f.copy(); s[r.random(N) < 0.5] = 0; s.tofile(pre + "s32.bin")
z16 = (h >> 16).astype(np.uint16); z16[rowmask(0.3)] = 0; z16.tofile(pre + "z16.bin")
ref = b.copy(); k = r.random(N) < 0.3; ref[k] = ref[k] + 3; ref.tofile(pre + "r32.bin")           # an earlier version: same zeros, a third of the values a little different
r16 = z16.copy(); k = r.random(N) < 0.3; r16[k] = r16[k] + 1; r16.tofile(pre + "r16.bin")
print("mixed inputs written:", pre, N, "values each")
