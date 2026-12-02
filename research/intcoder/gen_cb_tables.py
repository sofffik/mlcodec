"""append the codebooks of IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS to src_c/ggufq_tables.h (generated from gguf-py; ggml, MIT)"""
import sys
import numpy as np
from gguf import quants as Q
p = sys.argv[1]; s = open(p, encoding="utf-8").read()
if "GQ_IQ2XXS_GRID" in s: raise SystemExit("already there")
out = ["", "/* iq2xxs_grid, iq2xs_grid, iq2s_grid, iq3xxs_grid of ggml (MIT licence, ggml-common.h), as rows of dequantised", " * magnitudes; generated from gguf-py by research/intcoder/gen_cb_tables.py. */"]
for ty, nm in (("IQ2_XXS", "GQ_IQ2XXS_GRID"), ("IQ2_XS", "GQ_IQ2XS_GRID"), ("IQ2_S", "GQ_IQ2S_GRID"), ("IQ3_XXS", "GQ_IQ3XXS_GRID")):
    c = getattr(Q, ty); c.init_grid(); g = np.asarray(c.grid).reshape(c.grid_shape); gi = g.astype(np.int64); assert (gi == g).all() and gi.min() > 0 and gi.max() < 256
    assert len(np.unique(gi, axis=0)) == len(gi), ty
    out.append("static const unsigned char %s[%d][%d] = {" % (nm, gi.shape[0], gi.shape[1]))
    rows = ["{%s}" % ",".join(map(str, r)) for r in gi]
    for i in range(0, len(rows), 8): out.append("  " + ",".join(rows[i:i + 8]) + ",")
    out.append("};")
k = np.frombuffer(Q.IQ2_XXS.ksigns, np.uint8); i = np.arange(128); par = np.array([bin(v).count("1") & 1 for v in i])
assert (k == (i | (par << 7))).all(), "ksigns is not index | parity << 7"
open(p, "w", encoding="utf-8", newline="\n").write(s.rstrip("\n") + "\n" + "\n".join(out) + "\n")
print("tables appended; ksigns == index | parity << 7 holds")
