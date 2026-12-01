import sys; sys.path.insert(0, r'C:\tmp\industry\checkpoints\out\zipnn_pkg')
import numpy as np
from zipnn import ZipNN
rng=np.random.default_rng(0); g=(rng.standard_normal(4_000_000)*0.02).astype(np.float32)
for n in (4_000_000, 1<<20, 4_000_000):
    b=g[:n].tobytes(); z=ZipNN(bytearray_dtype='float32', threads=1); c=z.compress(b); d=bytes(z.decompress(c))
    a=np.frombuffer(b,np.uint8).reshape(-1,4); e=np.frombuffer(d,np.uint8).reshape(-1,4)
    print(n, d==b, [(a[:,k]!=e[:,k]).mean().round(3) for k in range(4)], a[:3], e[:3])
