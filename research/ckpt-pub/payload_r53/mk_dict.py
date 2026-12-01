"""Inputs for the dictionary kind of the mixed-width wrapper. usage: mk_dict.py <true float32 file> <16-bit-valued float32 file> <prefix> <values>
  <prefix>decay.bin   43% of the rows are 16-bit numbers multiplied 1100 times by float32(1 - 1e-7) (weight decay on untouched rows), the rest true float32
  <prefix>decayall.bin every value of that kind
  <prefix>five.bin    every low half is one of five values
  <prefix>many.bin    low halves from 1000 values (more than the dictionary holds)
  <prefix>int8.bin    weights quantized to 8 bits and multiplied back by a scale: 255 distinct values in all
  <prefix>dz.bin      decay.bin with a fifth of the rows set to zero (zero wrapper around the dictionary kind)"""
import sys, numpy as np
ft, fh, pre, N = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
r = np.random.default_rng(11); ROW = 512; rows = (N + ROW - 1) // ROW
f = np.resize(np.fromfile(ft, np.float32), N).copy(); h = np.resize(np.fromfile(fh, np.float32), N).copy()
def rowmask(p): return np.repeat(r.random(rows) < p, ROW)[:N]
d = h.copy(); c = np.float32(1 - 1e-7)
for _ in range(1100): d *= c
m = np.where(rowmask(0.43), d, f).astype(np.float32); m.tofile(pre + "decay.bin"); d.tofile(pre + "decayall.bin")
five = np.array([0x0000, 0x1234, 0x8000, 0xE450, 0xFFFF], np.uint32)
((f.view(np.uint32) & 0xFFFF0000) | five[r.integers(0, 5, N)]).astype(np.uint32).tofile(pre + "five.bin")
many = r.integers(0, 65536, 1000).astype(np.uint32)
((f.view(np.uint32) & 0xFFFF0000) | many[(r.random(N) ** 3 * 1000).astype(np.int64)]).astype(np.uint32).tofile(pre + "many.bin")
q = np.clip(np.round(f / np.float32(0.02) * 40), -127, 127).astype(np.int8); (q.astype(np.float32) * np.float32(0.000517)).astype(np.float32).tofile(pre + "int8.bin")
z = m.copy(); z[rowmask(0.2)] = 0; z.tofile(pre + "dz.bin")
print("dictionary inputs written:", pre, N, "values each")
