"""The integer coder (mlcodec.ints, src_c/fdli.c): exact for every type and shape, never above raw, the measured bars
against lzma hold, a grid is coded with the row above, and a damaged stream is refused."""
import lzma, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mlcodec.ints as ints


def rt(a, stride=None):
    a = np.asarray(a); b = ints.encode(a, stride=stride); o = ints.decode(b, a.dtype, a.shape)
    assert o.dtype == a.dtype and o.shape == a.shape and o.tobytes() == a.tobytes(), (a.dtype, a.shape, stride)
    return len(b)


def test_round_trips():
    r = np.random.default_rng(1); k = 0; B = 1 << 18
    for dt in (np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64):
        info = np.iinfo(dt)
        for n in (0, 1, 2, 5, 1000, B - 1, B + 1):
            for a in (r.integers(info.min, info.max, n, dtype=dt, endpoint=True), r.integers(0, 3, n).astype(dt), np.full(n, info.max, dt), (np.arange(n) * 3 + 5).astype(dt),
                      r.choice(np.array([info.min, info.max, 0, 1], dtype=dt), n), np.cumsum(r.integers(-40, 41, n)).astype(dt)):
                for stride in (0, 7, 640):
                    size = rt(a, stride); k += 1
                    assert size <= a.nbytes + 24 + 8 + 48 + 64, (dt, n, size)          # never above raw plus the headers
    rt(np.array(7, np.int64)); rt(np.zeros((0, 3), np.int32)); rt(r.integers(0, 2, (3, 5, 7)).astype(bool)); rt(np.tril(np.ones((300, 300), bool)))
    big = np.cumsum(r.integers(-9, 10, (1 << 22) + 12345)).astype(np.int32)       # more than one piece: parallel threads
    rt(big); rt(big[: 4_000_000].reshape(-1, 5))
    print("[PASS] %d streams exact, none above raw plus headers" % k)


def test_bars():
    """measured 2026-12-02; lzma on the same tensors: 22.6 / 44.8 / 81.3 / 26.7 / 3.7 % of raw"""
    r = np.random.default_rng(5); N = 1_000_000; ids = r.zipf(1.1, N) % 151936
    for name, a, bar in (("int64 token ids", ids.astype(np.int64), 0.200), ("int32 token ids", ids.astype(np.int32), 0.398), ("uint16 ids", (ids % 65536).astype(np.uint16), 0.755),
                         ("int32 indices 0..255", r.integers(0, 256, N, dtype=np.int32), 0.2505), ("0/1 mask in int32", r.integers(0, 2, N, dtype=np.int32), 0.0316),
                         ("int64 position ids", np.arange(N, dtype=np.int64), 0.0002), ("bool lower triangle", np.tril(np.ones((1024, 1024), bool)), 0.002)):
        size = rt(a); l = len(lzma.compress(np.ascontiguousarray(a).tobytes(), preset=6))
        assert size <= bar * a.nbytes, (name, size / a.nbytes, bar)
        assert size < l, (name, size, l)
        print("[PASS] %-22s %6.2f %% of raw (lzma %6.2f %%)" % (name, 100 * size / a.nbytes, 100 * l / a.nbytes))


def test_grid():
    """a smooth 2-D field: the row above must be used (a plain sequence costs more)"""
    y, x = np.mgrid[0:400, 0:600]; f = np.rint(3000 * np.sin(x / 37.0) * np.cos(y / 23.0) + 40 * np.sin(x * y / 9000.0)).astype(np.int32)
    g, s = rt(f), rt(f, stride=0)
    assert g < 0.9 * s, (g, s)
    print("[PASS] grid %d bytes, as a plain sequence %d" % (g, s))


def test_damaged():
    r = np.random.default_rng(9); a = np.cumsum(r.integers(-9, 10, 200_000)).astype(np.int32).reshape(-1, 500); b = ints.encode(a); wrong = refused = 0
    for t in range(600):
        c = bytearray(b); k = int(r.integers(0, len(c)))
        if t % 3 == 0: c[k] ^= 1 << int(r.integers(0, 8))
        elif t % 3 == 1: c = c[:k]
        else: c[k:k + 4] = bytes(r.integers(0, 256, 4, dtype=np.uint8).tolist())[:len(c) - k]
        try:
            o = ints.decode(bytes(c), a.dtype, a.shape); wrong += int(o.tobytes() != a.tobytes())
        except ValueError:
            refused += 1
    assert wrong == 0, wrong
    for bad in (lambda: ints.decode(b, np.int64, a.shape), lambda: ints.decode(b, a.dtype, (7,)), lambda: ints.decode(b"nope", a.dtype, a.shape), lambda: ints.encode(np.zeros(3, np.float32))):
        try:
            bad(); raise AssertionError("accepted a wrong call")
        except (ValueError, TypeError):
            pass
    print("[PASS] 600 damaged streams: %d refused, 0 returned wrong values" % refused)


def test_copy_mode():
    """a stream that repeats phrases (as token ids do): the copy mode must be chosen, stay exact, and refuse damage"""
    r = np.random.default_rng(3); phrases = [r.integers(0, 50000, int(r.integers(3, 30))) for _ in range(300)]
    ids = np.concatenate([phrases[int(k)] if r.random() < .7 else r.integers(0, 50000, 5) for k in r.integers(0, 300, 120000)])
    for dt in (np.int32, np.int64, np.uint16):
        a = ids.astype(dt); b = ints.encode(a); assert ints.decode(b, a.dtype, a.shape).tobytes() == a.tobytes()
        plain = sum(len(ints._one(a[c:c + ints.PIECE], int(a.dtype.kind == "i"), 0)) for c in range(0, a.size, ints.PIECE))
        assert b.count(ints.LZ) + b.count(ints.LZ2) >= 1 and len(b) < 0.3 * plain, (dt, len(b), plain)
    for a in (np.zeros(100000, np.int32), np.tile(np.arange(7, dtype=np.int64), 50000), np.tile(r.integers(0, 9, 1000), 400).astype(np.int8),
              np.tile(np.array([2 ** 63 - 1, -2 ** 63, 5], np.int64), 30000), np.tile(r.integers(0, 99, (1, 640)), (500, 1)).astype(np.int16)):
        rt(a)
    src = np.tile(r.integers(0, 50000, 5000), 40).astype(np.int32); b = ints.encode(src); assert b.count(ints.LZ) + b.count(ints.LZ2) >= 1; wrong = refused = 0
    for k in range(600):
        c = bytearray(b); q = int(r.integers(0, len(c)))
        if k % 3 == 0: c[q] ^= 1 << int(r.integers(0, 8))
        elif k % 3 == 1: c = c[:q]
        else: c[q:q + 4] = bytes(r.integers(0, 256, 4, dtype=np.uint8).tolist())[:len(c) - q]
        try:
            o = ints.decode(bytes(c), src.dtype, src.shape); wrong += int(o.tobytes() != src.tobytes())
        except ValueError:
            refused += 1
    assert wrong == 0, wrong
    print("[PASS] copy mode: chosen on repeating streams (under 30 %% of the plain coder), exact; 600 damaged streams, %d refused, 0 wrong" % refused)


def test_rank_form():
    """a vocabulary whose frequencies do not follow the size of the ids (as token ids): the rank form must be chosen,
    come within 3 % of the order-0 entropy, stay exact, and refuse damage"""
    r = np.random.default_rng(11); vocab = r.permutation(60000)[:8000]; p = 1.0 / np.arange(1, 8001) ** 1.1; p /= p.sum()
    a = vocab[r.choice(8000, 600000, p=p)].astype(np.int32); b = ints.encode(a); assert ints.decode(b, a.dtype, a.shape).tobytes() == a.tobytes()
    _, c = np.unique(a, return_counts=True); h = float(-(c * np.log2(c / a.size)).sum()) / 8; plain = len(ints._one(a, 1, 0))
    assert b.count(ints.RK) >= 1 and len(b) < 1.03 * h and len(b) < 0.9 * plain, (len(b), h, plain)
    for x in (r.choice(np.array([-7, 100000, 3, 2 ** 40, -2 ** 40], np.int64), 200000, p=[.5, .2, .15, .1, .05]), r.choice(r.integers(0, 60000, 3000), 500000).astype(np.uint16)):
        rt(x)
    wrong = refused = 0
    for k in range(600):
        c2 = bytearray(b); q = int(r.integers(0, len(c2)))
        if k % 3 == 0: c2[q] ^= 1 << int(r.integers(0, 8))
        elif k % 3 == 1: c2 = c2[:q]
        else: c2[q:q + 4] = bytes(r.integers(0, 256, 4, dtype=np.uint8).tolist())[:len(c2) - q]
        try:
            o = ints.decode(bytes(c2), a.dtype, a.shape); wrong += int(o.tobytes() != a.tobytes())
        except ValueError:
            refused += 1
    assert wrong == 0, wrong
    print("[PASS] rank form: %.2f %% of raw (order-0 entropy %.2f %%, plain coder %.2f %%), exact; 600 damaged streams, %d refused, 0 wrong" % (100 * len(b) / a.nbytes, 100 * h / a.nbytes, 100 * plain / a.nbytes, refused))


def test_versions():
    """streams of version 2 (written before 2026-12-03) still decode exactly, and damaged ones are refused; version 3
    (lanes for the context blocks, four-lane checksum) is what the coder writes now"""
    import ctypes
    lib = ints._load()
    if not hasattr(lib, "fdli_encode_v"):
        print("[SKIP] versions: this library has no fdli_encode_v"); return
    lib.fdli_encode_v.restype = ctypes.c_size_t
    lib.fdli_encode_v.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    r = np.random.default_rng(12); y, x = np.mgrid[0:700, 0:900]
    cases = [(np.cumsum(r.integers(-30, 31, 600_000)).astype(np.int32), 0), (np.rint(2000 * np.sin(x / 41.0) * np.cos(y / 29.0) + r.normal(0, 3, x.shape)).astype(np.int32), 900),
             (r.zipf(1.3, 300_000).astype(np.int64), 0), (r.integers(0, 2, 70_000).astype(np.uint8), 0), (r.integers(-2 ** 63, 2 ** 63 - 1, 5000, dtype=np.int64), 0),
             (np.cumsum(r.integers(-3, 4, (300, 7)), axis=0).astype(np.int16), 7), (np.arange(10, dtype=np.uint16), 0), (np.zeros(0, np.int32), 0)]
    sizes = {2: 0, 3: 0}; wrong = refused = tried = 0
    for a, stride in cases:
        flat = np.ascontiguousarray(a).reshape(-1); w = flat.dtype.itemsize; cap = lib.fdli_bound(flat.size, w); signed = int(flat.dtype.kind == "i")
        for ver in (2, 3):
            out = np.empty(cap, np.uint8); k = lib.fdli_encode_v(flat.ctypes.data, flat.size, w, signed, stride, out.ctypes.data, cap, ver)
            assert k and out[4] == ver, (ver, k)
            b = out[:k].tobytes(); sizes[ver] += k
            back = np.empty(max(flat.size, 1), flat.dtype); rc = lib.fdli_decode(b, k, back.ctypes.data, flat.size, w)
            assert rc == 0 and back[:flat.size].tobytes() == flat.tobytes(), (ver, flat.dtype, stride, rc)
            for t in range(60 if flat.size else 0):                  # damaged copies: refused or exact, never wrong
                c = bytearray(b); j = int(r.integers(0, len(c)))
                if t % 2: c[j] ^= 1 << int(r.integers(0, 8))
                else: c = c[:j]
                tried += 1; rc = lib.fdli_decode(bytes(c), len(c), back.ctypes.data, flat.size, w)
                if rc: refused += 1
                elif back[:flat.size].tobytes() != flat.tobytes(): wrong += 1
    assert wrong == 0, wrong
    v3 = ints.encode(cases[0][0], stride=0)
    assert v3[4:8] != b"" and bytes(v3[:4]) == b"FDLJ"
    print("[PASS] versions 2 and 3 both decode exactly (%d / %d bytes over %d streams); %d damaged copies: %d refused, 0 wrong" % (sizes[2], sizes[3], len(cases), tried, refused))


def test_crc32():
    """ints.crc32 (hardware CRC where the CPU has it) gives zlib.crc32's value for every length, offset and start value"""
    import zlib
    r = np.random.default_rng(21); big = r.integers(0, 256, 1 << 20, dtype=np.uint8).tobytes(); bad = 0
    for t in range(5000):
        n = int(r.integers(0, 5000)) if t % 3 else int(r.choice([0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 4096]))
        o = int(r.integers(0, 64)); b = big[o:o + n]; v = int(r.choice([0, 1, 0xFFFFFFFF, int(r.integers(0, 1 << 32))]))
        bad += ints.crc32(b, v) != zlib.crc32(b, v)
    a = r.integers(0, 1 << 30, (300, 7)).astype(np.int64)[:, ::2]          # a strided array: read as its C-order bytes
    bad += ints.crc32(a) != zlib.crc32(np.ascontiguousarray(a).tobytes())
    bad += ints.crc32(big) != zlib.crc32(big)
    assert bad == 0, bad
    print("[PASS] crc32: 5002 cases equal to zlib.crc32")


if __name__ == "__main__":
    test_round_trips(); test_bars(); test_grid(); test_damaged(); test_copy_mode(); test_rank_form(); test_versions(); test_crc32()
    print("integer coder tests passed")
