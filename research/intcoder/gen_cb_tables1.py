"""append the codebook of IQ1_S / IQ1_M (one table, 2048 rows of 8 values in -1, 0, 1, stored + 1) to src_c/ggufq_tables.h"""
import sys
import numpy as np
from gguf import quants as Q
p = sys.argv[1]; s = open(p, encoding="utf-8").read()
if "GQ_IQ1S_GRID" in s: raise SystemExit("already there")
a = Q.IQ1_S; a.init_grid(); g = np.asarray(a.grid).reshape(a.grid_shape); b = Q.IQ1_M; b.init_grid(); assert np.array_equal(g, np.asarray(b.grid).reshape(b.grid_shape)), "IQ1_M has another table"
gi = g.astype(np.int64); assert (gi == g).all() and set(np.unique(gi)) == {-1, 0, 1} and len(np.unique(gi, axis=0)) == len(gi) == 2048
out = ["", "/* iq1s_grid of ggml (MIT licence, ggml-common.h; IQ1_S and IQ1_M share it): 2048 rows of 8 values in -1, 0, 1,", " * stored + 1; generated from gguf-py by research/intcoder/gen_cb_tables1.py. */", "static const unsigned char GQ_IQ1S_GRID[2048][8] = {"]
rows = ["{%s}" % ",".join(map(str, r + 1)) for r in gi]
for i in range(0, len(rows), 8): out.append("  " + ",".join(rows[i:i + 8]) + ",")
out.append("};")
open(p, "w", encoding="utf-8", newline="\n").write(s.rstrip("\n") + "\n" + "\n".join(out) + "\n"); print("table appended")
