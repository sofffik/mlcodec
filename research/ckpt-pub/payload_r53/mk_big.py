import numpy as np
r = np.random.default_rng(77); n = 5000010
old = (r.standard_normal(n) * 0.02).astype(np.float32); new = (old * np.float32(1.0007) + (r.standard_normal(n) * 1e-5).astype(np.float32)).astype(np.float32)
old.tofile("b32r.bin"); new.tofile("b32t.bin"); old.astype(np.float16).tofile("b16r.bin"); new.astype(np.float16).tofile("b16t.bin")
