"""Which block modes does the coder choose on a file? Reads the first byte(s) of every block of the coded stream."""
import struct, sys, collections
import numpy as np
sys.path.insert(0, "C:/tmp/mlcodec-pkg")
import mlcodec
path, dt = sys.argv[1], sys.argv[2]
a = np.fromfile(path, dt); c = bytes(mlcodec.compress(a, level=0, threads=1))
assert c[:4] == b"FDL4", c[:8]
n, bs = struct.unpack("<QQ", c[8:24]); nb = (n + bs - 1) // bs; idx = 24
offs = [struct.unpack("<QI", c[idx + 20 * i: idx + 20 * i + 12]) for i in range(nb)]
base = 24 + 20 * nb
kinds = collections.Counter()
for off, ln in offs:
    for b0 in (off, base + off):
        if b0 + ln <= len(c): break
    first = c[b0]; label = {0x81: "narrowed: zero low half", 0x82: "narrowed: any 16-bit float (scalar check)", 0x83: "narrowed: plain IEEE half", 9: "zero wrapper", 10: "mixed wrapper kind %d" % c[b0 + 1], 6: "stored"}.get(first, "mode %d" % first)
    kinds[label] += 1
print("%s: %d values, %d blocks, %.2f%%" % (path.replace("\\", "/").split("/")[-1], n, nb, 100.0 * len(c) / a.nbytes))
for k, v in kinds.most_common(): print("   %3d blocks  %s" % (v, k))
u = a.view(np.uint32); m = u & 0x7FFFFFFF; e = m >> 23
sub = (m != 0) & (((e - 113) > 29) | ((u & 0x1FFF) != 0)) if dt == "float32" else None
if sub is not None:
    h = a.astype(np.float16); ok16 = (h.astype(np.float32).view(np.uint32) == u)
    print("   values outside the plain-IEEE-half test: %d (%.4f%%); of those still exact 16-bit floats: %d; blocks that contain at least one: %d of %d" % (
        int(sub.sum()), 100.0 * sub.mean(), int((sub & ok16).sum()), int(np.add.reduceat(sub, np.arange(0, n, bs)).astype(bool).sum()), nb))
