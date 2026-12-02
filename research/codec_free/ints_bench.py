"""Integer coder on another machine: (1) the coded bytes must be the same as on the Windows laptop (one hash over a fixed
set of streams built with integer arithmetic only), (2) size and speed next to pcodec, lzma and zstd on the same arrays."""
import hashlib, lzma, sys, time
import numpy as np, zstandard
import mlcodec.ints as ints


def fixed_set():
    r = np.random.default_rng(2026); y, x = np.mgrid[0:300, 0:500]
    walk = np.cumsum(r.integers(-9, 10, 600_000)).astype(np.int32)
    return [("ids", r.integers(0, 151936, 300_000, dtype=np.int64) // (1 + r.integers(0, 60, 300_000, dtype=np.int64)), 0), ("mask", r.integers(0, 2, 200_000, dtype=np.int32), 0),
            ("bytes", r.integers(-90, 91, 250_000).astype(np.int8), 0), ("ramp", np.arange(100_000, dtype=np.int64) * 7 - 5, 0), ("walk", walk, 0), ("grid", walk[:150_000].reshape(300, 500) + (x * y // 64).astype(np.int32), 500),
            ("wide", r.integers(-2 ** 63, 2 ** 63 - 1, 50_000, dtype=np.int64), 0), ("u16", r.integers(0, 65536, 120_000, dtype=np.uint16), 0), ("tri", np.tril(np.ones((700, 700), np.uint8)), 700)]


def main():
    h = hashlib.sha256(); tot = 0
    for name, a, stride in fixed_set():
        b = ints.encode(a, stride=stride, threads=1); assert ints.decode(b, a.dtype, a.shape).tobytes() == np.ascontiguousarray(a).tobytes(); h.update(b); tot += len(b)
    print("DETERMINISM sha256 of the %d coded bytes of the fixed set: %s" % (tot, h.hexdigest()), flush=True)
    if len(sys.argv) > 1 and sys.argv[1] == "hash": return
    from pcodec import standalone, ChunkConfig
    r = np.random.default_rng(5); N = 4_000_000; ids = r.zipf(1.1, N) % 151936; y, x = np.mgrid[0:1500, 0:2400]
    field = np.rint(9000 * np.sin(x / 61.0) * np.cos(y / 47.0) + 300 * np.sin(x * y / 90000.0) + r.normal(0, 6, x.shape)).astype(np.int32)
    sets = [("int64 token ids", ids.astype(np.int64), 0), ("int32 token ids", ids.astype(np.int32), 0), ("uint16 ids", (ids % 65536).astype(np.uint16), 0), ("int32 indices 0..255", r.integers(0, 256, N, dtype=np.int32), 0),
            ("0/1 mask in int32", r.integers(0, 2, N, dtype=np.int32), 0), ("int64 position ids", np.arange(N, dtype=np.int64), 0), ("int32 smooth field 1500x2400 + noise", field, 2400),
            ("int8 weights, normal sd 20", np.clip(np.rint(r.standard_normal(N) * 20), -127, 127).astype(np.int8), 0)]

    def clock(f, rep=3):
        best = 1e9; out = None
        for _ in range(rep):
            t0 = time.perf_counter(); out = f(); best = min(best, time.perf_counter() - t0)
        return out, best
    print("SIZE (%% of raw) and SPEED (MB/s of the original bytes, best of 3, ONE thread for ours) on this machine: encode / decode")
    for name, a, stride in sets:
        raw = np.ascontiguousarray(a).tobytes(); mb = len(raw) / 1e6; row = []
        b, te = clock(lambda: ints.encode(a, stride=stride, threads=1)); o, td = clock(lambda: ints.decode(b, a.dtype, a.shape, threads=1)); assert o.tobytes() == raw
        row.append("ours %6.2f %% %5.0f / %5.0f" % (100 * len(b) / len(raw), mb / te, mb / td))
        b4, te4 = clock(lambda: ints.encode(a, stride=stride)); _, td4 = clock(lambda: ints.decode(b4, a.dtype, a.shape)); row.append("ours, all threads %5.0f / %5.0f" % (mb / te4, mb / td4))
        if a.dtype != np.int8:
            flat = np.ascontiguousarray(a).reshape(-1); p, te = clock(lambda: standalone.simple_compress(flat, ChunkConfig(compression_level=8))); _, td = clock(lambda: standalone.simple_decompress(p))
            row.append("pcodec %6.2f %% %5.0f / %5.0f" % (100 * len(p) / len(raw), mb / te, mb / td))
        z, te = clock(lambda: lzma.compress(raw, preset=6), 1); _, td = clock(lambda: lzma.decompress(z), 1); row.append("lzma %6.2f %% %4.0f / %4.0f" % (100 * len(z) / len(raw), mb / te, mb / td))
        c = zstandard.ZstdCompressor(level=19); z, te = clock(lambda: c.compress(raw), 1); _, td = clock(lambda: zstandard.ZstdDecompressor().decompress(z)); row.append("zstd-19 %6.2f %% %4.0f / %5.0f" % (100 * len(z) / len(raw), mb / te, mb / td))
        print("  %-38s %s" % (name, " | ".join(row)), flush=True)
    print("INTS BENCH DONE", flush=True)


if __name__ == "__main__":
    main()
