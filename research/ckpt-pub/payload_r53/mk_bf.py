import numpy as np
for a, b in (("x_t32.bin", "bf_t.bin"), ("x_r32.bin", "bf_r.bin")):
    (np.fromfile(a, np.uint32) >> 16).astype(np.uint16).tofile(b)
print("bfloat16 files written")
