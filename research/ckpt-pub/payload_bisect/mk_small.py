"""Small generated inputs for the self-test on every system: 1,200,003 values (two blocks), weight-like data and random bytes."""
import numpy as np
r = np.random.default_rng(2026); n = 1200003
old = (r.standard_normal(n) * 0.02).astype(np.float32); new = (old * np.float32(1.0007) + (r.standard_normal(n) * 1e-5).astype(np.float32)).astype(np.float32)
old.tofile("g32r.bin"); new.tofile("g32t.bin"); old.astype(np.float16).tofile("g16r.bin"); new.astype(np.float16).tofile("g16t.bin")
r.integers(0, 256, n * 4, dtype=np.uint8).tofile("grnd.bin")
print("generated test inputs")
