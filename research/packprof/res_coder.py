"""the residual stream of predicted codes (zigzag, one byte a weight, mostly zero): zstd as today against the integer coder"""
import sys, time
import numpy as np, zstandard as zs
sys.path.insert(0, "C:/tmp/mlcodec-pkg")
import mlcodec.ints as I
rng = np.random.default_rng(2); N = 1 << 25
for label, p0 in (("99.9 % exact", .999), ("99 % exact", .99), ("95 % exact (Sharp-Spark Q6_K)", .95), ("85 % exact", .85), ("50 % exact", .5)):
    r = rng.random(N); pm = (1 - p0)
    v = np.where(r < p0, 0, np.where(r < p0 + .45 * pm, 1, np.where(r < p0 + .9 * pm, 2, rng.integers(3, 9, N)))).astype(np.uint8)   # zigzag: 1 = -1, 2 = +1, rarely more
    # bursts: errors cluster in blocks, as on real tensors (a badly predicted sub-block)
    b = v.reshape(-1, 16); hot = rng.random(b.shape[0]) < (1 - p0) * 0.5; b[hot] = rng.integers(0, 5, (int(hot.sum()), 16)); v = b.reshape(-1)
    cnt = np.bincount(v, minlength=256) / v.size; H = float(-(cnt[cnt > 0] * np.log2(cnt[cnt > 0])).sum()); raw = v.tobytes(); out = []
    for name, enc, dec in (("zstd -9, all threads (today)", lambda: zs.ZstdCompressor(level=9, threads=-1).compress(raw), lambda b: zs.ZstdDecompressor().decompress(b, max_output_size=N)),
                           ("zstd -3, all threads", lambda: zs.ZstdCompressor(level=3, threads=-1).compress(raw), lambda b: zs.ZstdDecompressor().decompress(b, max_output_size=N)),
                           ("integer coder, row = 256", lambda: I.encode(v, stride=0), lambda b: I.decode(b, np.uint8, (N,)))):
        t = time.perf_counter(); blob = enc(); te = time.perf_counter() - t; t = time.perf_counter(); back = dec(blob); td = time.perf_counter() - t
        assert bytes(back) == raw if isinstance(back, (bytes, bytearray)) else np.array_equal(back, v)
        out.append("%s: %.3f bits, enc %4.0f / dec %4.0f MB/s" % (name, 8 * len(blob) / N, N / 1e6 / te, N / 1e6 / td))
    print("%-30s order-0 entropy %.3f bits | " % (label, H) + " | ".join(out))
