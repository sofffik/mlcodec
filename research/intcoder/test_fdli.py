"""fdli (integer coder) against the plan: exact round trips, the five checkpoint tensors against lzma, the ERA5 fields
against the on-paper cost and pcodec, speed, and damaged streams."""
import ctypes, glob, lzma, os, sys, time
import numpy as np

LIB = ctypes.CDLL(os.environ.get("FDLI_LIB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "fdli.dll" if os.name == "nt" else "libfdli.so")))
LIB.fdli_bound.restype = ctypes.c_size_t; LIB.fdli_bound.argtypes = [ctypes.c_size_t, ctypes.c_int]
LIB.fdli_encode.restype = ctypes.c_size_t; LIB.fdli_encode.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
LIB.fdli_decode.restype = ctypes.c_int; LIB.fdli_decode.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]


def enc(a, stride=0):
    a = np.ascontiguousarray(a); w = a.dtype.itemsize; cap = LIB.fdli_bound(a.size, w); out = np.empty(cap, np.uint8)
    n = LIB.fdli_encode(a.ctypes.data, a.size, w, int(a.dtype.kind == "i"), stride, out.ctypes.data, cap)
    assert n, "encode failed"; return out[:n].tobytes()


def dec(blob, dtype, n):
    b = np.frombuffer(blob, np.uint8); out = np.empty(n, dtype); rc = LIB.fdli_decode(b.ctypes.data, len(blob), out.ctypes.data, n, out.dtype.itemsize)
    return rc, out


def rt(a, stride=0):
    a = np.ascontiguousarray(a).ravel(); b = enc(a, stride); rc, o = dec(b, a.dtype, a.size)
    assert rc == 0 and o.tobytes() == a.tobytes(), "round trip failed: %s n=%d stride=%d rc=%d" % (a.dtype, a.size, stride, rc); return len(b)


def roundtrips():
    r = np.random.default_rng(1); k = 0; B = 1 << 18
    for dt in (np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64):
        info = np.iinfo(dt)
        for n in (0, 1, 2, 3, 5, 17, 1000, B - 1, B, B + 1, 2 * B + 77):
            for kind in ("full", "small", "const", "ramp", "extremes", "walk"):
                if kind == "full": a = r.integers(info.min, info.max, n, dtype=dt, endpoint=True)
                elif kind == "small": a = r.integers(0, 3, n).astype(dt)
                elif kind == "const": a = np.full(n, info.max, dt)
                elif kind == "ramp": a = (np.arange(n) * 3 + 5).astype(dt)
                elif kind == "extremes": a = r.choice(np.array([info.min, info.max, 0, 1], dtype=dt), n)
                else: a = np.cumsum(r.integers(-40, 41, n)).astype(dt)
                for stride in (0, 7, 640):
                    rt(a, stride); k += 1
    print("round trips: %d streams, every one exact (8 types, 11 lengths, 6 kinds of data, 3 row lengths)" % k, flush=True)


def synthetic():
    r = np.random.default_rng(5); N = 4_000_000; ids = r.zipf(1.1, N) % 151936
    sets = [("int64 token ids", ids.astype(np.int64), 0, 22.4, 32.4), ("int32 token ids", ids.astype(np.int32), 0, 44.4, 64.0), ("uint16 ids", (ids % 65536).astype(np.uint16), 0, 80.9, 82.9),
            ("int32 indices 0..255", r.integers(0, 256, N, dtype=np.int32), 0, 26.1, 50.5), ("0/1 mask in int32", r.integers(0, 2, N, dtype=np.int32), 0, 3.7, 15.8),
            ("int64 arange (position ids)", np.arange(N, dtype=np.int64), 0, None, None), ("bool lower triangle 2048x2048", np.tril(np.ones((2048, 2048), np.uint8)).ravel(), 2048, None, None),
            ("int8 weights, normal sd 20", np.clip(np.rint(r.standard_normal(N) * 20), -127, 127).astype(np.int8), 0, None, None)]
    print("CHECKPOINT-STYLE TENSORS, 4 M values, % of raw: fdli measured | lzma on this machine | recorded: lzma, package before")
    for name, a, stride, lz, old in sets:
        t0 = time.perf_counter(); b = enc(a, stride); te = time.perf_counter() - t0; t0 = time.perf_counter(); rc, o = dec(b, a.dtype, a.size); td = time.perf_counter() - t0
        assert rc == 0 and o.tobytes() == a.tobytes()
        l = len(lzma.compress(a.tobytes(), preset=6))
        print("  %-30s fdli %6.2f | lzma %6.2f | recorded %s %s | encode %5.0f MB/s decode %5.0f MB/s | predictor %d" % (name, 100 * len(b) / a.nbytes, 100 * l / a.nbytes,
              "%.1f" % lz if lz else "-", "%.1f" % old if old else "-", a.nbytes / te / 1e6, a.nbytes / td / 1e6, b[7]), flush=True)


def era5():
    import numcodecs
    from pcodec import standalone, ChunkConfig
    sys.path.insert(0, "C:/tmp/mlcodec-pkg"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import mlcodec.rules as rules
    from cost_model import med_resid
    bl = numcodecs.Blosc(); paper = {"10m_u_component_of_wind": 8.553, "2m_temperature": 7.618, "mean_sea_level_pressure": 5.893, "total_precipitation": 4.244}
    print("ERA5 SURFACE FIELDS (whole numbers recovered by mlcodec.rules), bits per value")
    for f in sorted(glob.glob("C:/tmp/industry/era5/dl/*.1*")):
        name = os.path.basename(f).rsplit(".", 1)[0]; v = np.frombuffer(bl.decode(open(f, "rb").read()), "<f4").reshape(721, 1440); N = v.size
        r = rules.detect(v)
        if r is None: continue
        n = r["n"].astype(np.int32); b = enc(n, 1440); rc, o = dec(b, np.int32, N); assert rc == 0 and np.array_equal(o, n)
        res = med_resid(n.astype(np.int64).reshape(721, 1440), True).ravel()
        print("  %-36s fdli measured %.3f (predictor %d) | on paper %s | median + pcodec, as in the study %.3f | pcodec on the whole numbers %.3f | package today %.3f"
              % (os.path.basename(f), 8 * len(b) / N, b[7], "%.3f" % paper[name] if f.endswith("1000000") else "-", 8 * len(standalone.simple_compress(res, ChunkConfig(compression_level=8))) / N,
                 8 * len(standalone.simple_compress(n, ChunkConfig(compression_level=8))) / N, 8 * len(rules.encode(v)) / N), flush=True)


def damaged():
    r = np.random.default_rng(9); a = np.cumsum(r.integers(-9, 10, 300_000)).astype(np.int32); b = bytearray(enc(a, 640)); bad = same = err = 0
    for t in range(3000):
        c = bytearray(b); k = int(r.integers(0, len(c)))
        if t % 3 == 0: c[k] ^= 1 << int(r.integers(0, 8))
        elif t % 3 == 1: c = c[:k]
        else: c[k:k + 4] = bytes(r.integers(0, 256, 4, dtype=np.uint8).tolist())[:len(c) - k]
        rc, o = dec(bytes(c), np.int32, a.size)
        if rc != 0: err += 1
        elif np.array_equal(o, a): same += 1
        else: bad += 1
    print("damaged streams: 3000 tried (bit flips, cuts, 4 overwritten bytes): %d refused, %d decoded to the right values, %d decoded to wrong values without an error; no crash" % (err, same, bad), flush=True)


if __name__ == "__main__":
    what = sys.argv[1:] or ["roundtrips", "synthetic", "era5", "damaged"]
    for w in what: globals()[w]()
