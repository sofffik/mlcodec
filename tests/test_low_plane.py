"""pytest tests/  (or: python tests/test_low_plane.py)      NumPy only.

16-bit values whose low bits are not random (block form 14): an IEEE half that holds a bfloat16 number has three zero
mantissa bits, and so has every half-precision file converted from bfloat16 weights. The plain coder kept that low
plane as a raw byte a value (84.4 % of raw for such a file); form 14 codes both planes (about 66 %)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mlcodec


def _bf16_bits(x32):
    """float32 -> bfloat16 bit patterns, round to nearest even (the package's own conversion)"""
    return mlcodec._cast_bits(np.ascontiguousarray(x32).view(np.uint32), "float32", "bfloat16")


def _half_of_bf16(n, r, scale=0.02):
    """half-precision values that are bfloat16 numbers: what a converter writes from bfloat16 weights"""
    b = _bf16_bits((r.standard_normal(n) * scale).astype(np.float32))
    return (b.astype(np.uint32) << 16).view(np.float32).astype(np.float16)


def _rt(a, level=0, threads=1, dtype=None):
    c = mlcodec.compress(a, threads=threads, level=level)
    b = mlcodec.decompress(c, dtype or a.dtype, a.shape, threads=threads)
    assert np.asarray(b).tobytes() == np.asarray(a).tobytes()
    return len(c) / np.asarray(a).nbytes, c


def test_half_holding_bfloat16_values():
    r = np.random.default_rng(21); a = _half_of_bf16(2_500_013, r)                          # three blocks, the last one short
    assert float(np.mean((a.view(np.uint16) & 7) == 0)) > 0.99
    for level in (0, 1):
        ratio, c = _rt(a, level)
        assert 0.62 < ratio < 0.70, (level, ratio)                                          # the plain coder: 0.84
        assert _rt(a, level, threads=3)[1] == c                                             # same bytes for any thread count
    for n in (1, 2, 7, 255, 256, 257, 1000, 16383, 16384, 16385, 1 << 20, (1 << 20) + 1):   # sizes around the switch-on points
        for level in (0, 1): _rt(a[:n], level)


def test_other_16_bit_data_is_left_alone():
    """True half-precision values and true bfloat16 weights have a random low plane: the same sizes as before."""
    r = np.random.default_rng(22); n = 1_500_000
    h = (r.standard_normal(n) * 0.02).astype(np.float32).astype(np.float16)
    assert 0.80 < _rt(h, 0)[0] < 0.88 and 0.80 < _rt(h, 1)[0] < 0.88
    b = mlcodec.as_bf16(_bf16_bits((r.standard_normal(n) * 0.02).astype(np.float32)).view(np.int16))
    for level in (0, 1):
        c = mlcodec.compress(b, level=level); back = mlcodec.decompress(c, "bfloat16", (n,))
        back = back.view(__import__("torch").int16).numpy() if not isinstance(back, np.ndarray) else np.asarray(back).view(np.int16)
        assert back.tobytes() == np.asarray(b).tobytes() and 0.60 < len(c) / (2 * n) < 0.70


def test_fewer_bits_zeros_and_mixtures():
    r = np.random.default_rng(23); n = 1_400_000
    x = (r.standard_normal(n) * 0.02).astype(np.float32)
    q = (x.view(np.uint32) & np.uint32(0xFFF80000)).view(np.float32).astype(np.float16)     # four mantissa bits kept
    plain = _rt((r.standard_normal(n) * 0.02).astype(np.float32).astype(np.float16), 1)[0]
    assert _rt(q, 0)[0] < plain - 0.25 and _rt(q, 1)[0] < plain - 0.25
    a = _half_of_bf16(n, r)
    z = a.copy(); z[r.random(n) < 0.10] = 0                                                 # a zero wrapper around the form
    assert _rt(z, 0)[0] < 0.66 and _rt(z, 1)[0] < 0.66
    m = a.copy(); m[n // 2:] = (r.standard_normal(n - n // 2) * 0.02).astype(np.float32).astype(np.float16)   # half of the tensor has random low bits
    _rt(m, 0); _rt(m, 1)
    f = a.astype(np.float32)                                                                # the same numbers stored as float32: narrowed to halves first
    for level in (0, 1): assert _rt(f, level)[0] < 0.36
    _rt(np.zeros(5000, np.float16), 0); _rt(np.full(5000, 1.5, np.float16), 0)              # one symbol in each plane
    s = a[:70000].copy(); s[::2] = np.float16(0.25)
    _rt(s, 0); _rt(s, 1)


def test_damaged_streams_are_rejected():
    r = np.random.default_rng(24); a = _half_of_bf16(300_000, r); ratio, c = _rt(a, 0)
    assert ratio < 0.70
    wrong = 0; rejected = 0; harmless = 0
    for _ in range(400):
        b = bytearray(c); k = int(r.integers(24, len(b))); b[k] ^= int(r.integers(1, 256))
        try: back = mlcodec.decompress(bytes(b), a.dtype, a.shape)
        except ValueError: rejected += 1; continue                                    # DecodeError is a ValueError; a damaged header is reported as a plain one
        if np.asarray(back).tobytes() == a.tobytes(): harmless += 1
        else: wrong += 1
    for cut in (25, len(c) // 3, len(c) - 9, len(c) - 1):
        try: mlcodec.decompress(c[:cut], a.dtype, a.shape); wrong += 1
        except ValueError: rejected += 1
    assert wrong == 0, (wrong, rejected, harmless)
    print("damaged form-14 streams: %d rejected, %d harmless, %d wrong" % (rejected, harmless, wrong))


def _bf16(x32): return mlcodec.as_bf16(_bf16_bits(x32).view(np.int16))


def _rt16(a, level, threads=1):
    """round trip of a bfloat16 array; returns (ratio, bytes)"""
    c = mlcodec.compress(a, threads=threads, level=level); back = mlcodec.decompress(c, "bfloat16", np.asarray(a).shape, threads=threads)
    back = back.view(__import__("torch").int16).numpy() if not isinstance(back, np.ndarray) else np.asarray(back).view(np.int16)
    assert back.tobytes() == np.asarray(a).tobytes()
    return len(c) / np.asarray(a).nbytes, c


def test_mantissa_coded_with_the_exponent():
    """Form 14, kind 1 (compact profile): in trained weights the top mantissa bits depend on the exponent."""
    r = np.random.default_rng(31); n = 2_300_017
    w = _bf16((r.standard_normal(n) * 0.02).astype(np.float32))
    fast, _ = _rt16(w, 0); comp, c = _rt16(w, 1)
    assert comp < fast - 0.004, (fast, comp)                                                # about 0.7 % of the file on normal weights
    assert c[24 + 20 * 3] == 14 and c[24 + 20 * 3 + 1] == 1                                 # three blocks; the first is of the new kind
    assert _rt16(w, 1, threads=3)[1] == c                                                   # same bytes for any thread count
    for k in (1, 255, 4095, 4096, 4097, 65536, (1 << 20) - 1, 1 << 20, (1 << 20) + 1):     # around the switch-on point and the block size
        _rt16(mlcodec.as_bf16(np.asarray(w).view(np.int16)[:k].copy()), 1)
    wide = _bf16((r.standard_normal(n) * np.exp(r.uniform(-40, 3, n))).astype(np.float32))  # more than sixty exponents: most of them rare
    _rt16(wide, 1); _rt16(wide, 0)
    huge = _bf16(np.exp(r.uniform(-80, 80, 300_000)).astype(np.float32))                    # over two hundred exponents: the form must step aside
    _rt16(huge, 1)
    tail = _bf16((r.standard_t(2, n) * 0.01).astype(np.float32)); _rt16(tail, 1)            # heavy tails
    z = np.asarray(w).view(np.int16).copy(); z[r.random(n) < 0.2] = 0; _rt16(mlcodec.as_bf16(z), 1)   # inside a zero wrapper
    one = _bf16(np.full(70_000, 0.125, np.float32)); _rt16(one, 1)                          # a single symbol
    f32 = (np.asarray(w).view(np.uint16).astype(np.uint32) << 16).view(np.float32)          # the same numbers as float32: narrowed, then the form
    c32 = mlcodec.compress(f32, level=1); assert np.asarray(mlcodec.decompress(c32, "float32", f32.shape)).tobytes() == f32.tobytes() and len(c32) / f32.nbytes < 0.33
    wrong = rejected = harmless = 0                                                         # damaged streams of the new kind
    small = mlcodec.as_bf16(np.asarray(w).view(np.int16)[:400_000].copy()); _, cs = _rt16(small, 1)
    assert cs[24 + 20] == 14 and cs[24 + 20 + 1] == 1
    for _ in range(500):
        b = bytearray(cs); k = int(r.integers(24, len(b))); b[k] ^= int(r.integers(1, 256))
        try: back = mlcodec.decompress(bytes(b), "bfloat16", (400_000,))
        except ValueError: rejected += 1; continue
        back = back.view(__import__("torch").int16).numpy() if not isinstance(back, np.ndarray) else np.asarray(back).view(np.int16)
        if back.tobytes() == np.asarray(small).tobytes(): harmless += 1
        else: wrong += 1
    assert wrong == 0, (wrong, rejected, harmless)
    print("damaged kind-1 streams: %d rejected, %d harmless, %d wrong; normal weights fast %.4f, compact %.4f of raw" % (rejected, harmless, wrong, fast, comp))


if __name__ == "__main__":
    test_half_holding_bfloat16_values(); test_other_16_bit_data_is_left_alone(); test_fewer_bits_zeros_and_mixtures(); test_damaged_streams_are_rejected()
    test_mantissa_coded_with_the_exponent()
    print("low-plane tests passed")
