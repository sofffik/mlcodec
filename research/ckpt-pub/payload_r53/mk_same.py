"""Targets that differ little from a reference. usage: mk_same.py <reference file> <16|32> <prefix> [values]
Writes <prefix>ref.bin (the reference, cut to `values`), same.bin, one.bin (one value changed), c2.bin (2% of the values
changed by 1-2 units), c30.bin, c60.bin (30% / 60% changed), rows.bin (30% of the rows of 512 changed, by more)."""
import sys, numpy as np
src, w, pre = sys.argv[1], int(sys.argv[2]), sys.argv[3]; dt = np.uint16 if w == 16 else np.uint32
ref = np.fromfile(src, dt)
if len(sys.argv) > 4: ref = np.resize(ref, int(sys.argv[4]))
n = ref.size; r = np.random.default_rng(21); ref.tofile(pre + "ref.bin"); ref.tofile(pre + "same.bin")
def bump(mask, hi): x = ref.copy(); x[mask] += r.integers(1, hi, int(mask.sum())).astype(dt); return x
bump(np.arange(n) == n // 3, 2).tofile(pre + "one.bin")
for p, name in ((0.02, "c2"), (0.3, "c30"), (0.6, "c60")): bump(r.random(n) < p, 4 if p > 0.1 else 3).tofile(pre + name + ".bin")
bump(np.repeat(r.random(n // 512 + 1) < 0.3, 512)[:n], 200).tofile(pre + "rows.bin")
print("near-reference targets written:", pre, n, "values of", w, "bits")
