"""Lossless size of the first moments saved by lossy_gpu6.py (float32), with our codec (mlcodec, both profiles) and zstd."""
import sys, time, numpy as np
sys.path.insert(0, "/content/mlpkg")
import mlcodec
m = np.load(sys.argv[1]); print("first moments: %.1f M values, %.1f%% exact zeros" % (m.size / 1e6, 100 * np.mean(m == 0)))
for level, name in ((0, "fast"), (1, "compact")):
    t = time.time(); c = mlcodec.compress(m, level=level); te = time.time() - t
    assert mlcodec.decompress(c, m.dtype, m.shape).tobytes() == m.tobytes()
    print("   mlcodec %-8s %6.2f%% of float32 = %5.2f bits per value  (%.0f MB/s, exact round trip)" % (name, 100 * len(c) / m.nbytes, 8 * len(c) / m.size, m.nbytes / 1e6 / te))
try:
    import zstandard; c = zstandard.ZstdCompressor(level=19, threads=4).compress(m.tobytes()); print("   zstd -19          %6.2f%% of float32 = %5.2f bits per value" % (100 * len(c) / m.nbytes, 8 * len(c) / m.size))
except ImportError: print("   zstd not installed")
