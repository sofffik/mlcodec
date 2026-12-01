import sys, numpy as np
sys.path.insert(0, "/content/mlpkg")
import mlcodec
m = np.load("/content/m_T16mx.npy"); u = m.view(np.uint32)
b16 = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)          # round to nearest bfloat16
for level, name in ((0, "fast"), (1, "compact")):
    c = mlcodec.compress(b16.view(np.float16), level=level); assert mlcodec.decompress(c, "float16", b16.shape).tobytes() == b16.view(np.float16).tobytes()
    print("bfloat16 first moments, mlcodec %-8s %6.2f%% of 16 bits = %5.2f bits per value" % (name, 100 * len(c) / b16.nbytes, 8 * len(c) / b16.size))
