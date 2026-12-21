"""Inputs of the frozen-format test (tests/test_format_frozen.py): fixed arrays built from integer random numbers only,
so every machine builds the same bits, and the list of (case, how it is coded). Each case is chosen so that one
block form of the fdl4 bitstream, or one container format, is written; the test checks which form it got.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md)."""
import numpy as np

N = 30_000                       # values a case: above every switch-on point that matters, small enough to store


def _g(seed):
    return np.random.Generator(np.random.PCG64(20261203 + seed))


def bf16_weights(seed, n=N, lean=False):
    """bfloat16 bit patterns shaped like trained weights: a few exponents, the commonest near 2^-6"""
    r = _g(seed); sign = (r.integers(0, 2, n) << 15).astype(np.uint16)
    e = (118 + np.minimum(r.integers(0, 8, n), r.integers(0, 8, n))).astype(np.uint16)
    m = ((r.integers(0, 128, n) * r.integers(0, 128, n)) >> 7) if lean else r.integers(0, 128, n)
    return (sign | (e << 7) | m.astype(np.uint16)).astype(np.uint16)


def f32_weights(seed, n=N):
    r = _g(seed); sign = (r.integers(0, 2, n).astype(np.uint32) << 31)
    e = (118 + np.minimum(r.integers(0, 8, n), r.integers(0, 8, n))).astype(np.uint32)
    return (sign | (e << 23) | r.integers(0, 1 << 23, n).astype(np.uint32)).astype(np.uint32)


def half_weights(seed, n=N):
    r = _g(seed); sign = (r.integers(0, 2, n) << 15).astype(np.uint16)
    e = (10 + r.integers(0, 5, n)).astype(np.uint16)
    return (sign | (e << 10) | r.integers(0, 1024, n).astype(np.uint16)).astype(np.uint16)


def steps(x, frac, step, seed):
    """x with a share `frac` of its values moved by up to `step` representable values (ordered integers, as fdl4 reads them)"""
    r = _g(seed); bits = 32 if x.dtype == np.uint32 else 16; mag = (1 << (bits - 1)) - 1; full = (1 << bits) - 1
    u = x.astype(np.int64); o = u ^ np.where(u >> (bits - 1), mag, 0)            # magnitude bits of negative values flipped
    o = np.where(o >> (bits - 1), o - (1 << bits), o)                              # read as a signed number
    m = r.integers(0, 1 << 20, x.size) < int(frac * (1 << 20)); d = r.integers(1, step + 1, x.size) * np.where(r.integers(0, 2, x.size) == 0, 1, -1)
    o = np.clip(np.where(m, o + d, o), -(1 << (bits - 1)), mag) & full
    return (o ^ np.where(o >> (bits - 1), mag, 0)).astype(x.dtype)


def cases():
    """[(name, dtype name, target bits, reference bits or None, level)]"""
    out = []
    w = bf16_weights(1); h = half_weights(2); f = f32_weights(3)
    out.append(("bf16 single fast", "bfloat16", w, None, 0))                                  # planes, single (7)
    out.append(("bf16 single compact", "bfloat16", bf16_weights(4, lean=True), None, 1))      # form 14 kind 1
    out.append(("half single compact", "float16", h, None, 1))                                # rANS single (1)
    out.append(("half holding bfloat16", "float16", (bf16_weights(5).astype(np.uint32) << 16).view(np.float32).astype(np.float16).view(np.uint16), None, 0))   # form 14 kind 0
    z = w.copy(); z[_g(6).integers(0, 10, N) == 0] = 0
    out.append(("bf16 with zeros", "bfloat16", z, None, 0))                                   # zero wrapper (9)
    out.append(("f32 single fast", "float32", f, None, 0))                                    # prefix codes, single (3)
    out.append(("f32 single compact", "float32", f, None, 1))                                 # rANS single (1)
    out.append(("f32 holding bfloat16", "float32", w.astype(np.uint32) << 16, None, 0))       # narrowed to 16 bits (0x81)
    tiny = ((w & np.uint16(0x807F)) | (np.uint16(95) << 7)).astype(np.uint16)              # bfloat16 numbers too small for an IEEE half
    mx = f.copy(); k = _g(7).integers(0, 4, N) == 0; mx[k] = (tiny[k].astype(np.uint32) << 16)
    out.append(("f32 mixed widths", "float32", mx, None, 0))                                  # mixed-width wrapper (10, kind 1)
    out.append(("bf16 delta fast", "bfloat16", steps(w, 0.9, 40, 8), w, 0))                    # planes, delta (8)
    out.append(("f32 delta fast", "float32", steps(f, 1.0, 5000, 9), f, 0))                    # prefix codes, delta (2)
    out.append(("f32 delta compact", "float32", steps(f, 1.0, 5000, 9), f, 1))                 # mode 13 or rANS delta (0)
    out.append(("bf16 few changed fast", "bfloat16", steps(w, 0.02, 1, 10), w, 0))             # unchanged values marked (11)
    out.append(("bf16 small steps fast", "bfloat16", steps(w, 0.9, 1, 11), w, 0))              # small steps as bytes (12)
    out.append(("bf16 delta compact", "bfloat16", steps(w, 0.7, 3, 12), w, 1))                 # mode 13
    out.append(("same as reference", "bfloat16", w.copy(), w, 0))                             # block equals its reference (11, count 0)
    five = np.array([0x0000, 0x1234, 0x8000, 0xE450, 0xFFFF], np.uint32)
    lo = (f & np.uint32(0xFFFF0000)) | five[_g(14).integers(0, 5, N)]
    out.append(("f32 low halves from a dictionary", "float32", lo, None, 0))                  # mixed-width wrapper, kind 4
    hx = (h.astype(np.int64) & 0x7FFF); hh = np.where(hx >= 0x400, h, h | 0x400).astype(np.uint16)   # normal halves only
    ie = ((hh.astype(np.uint32) & 0x8000) << 16) | ((((hh.astype(np.uint32) & 0x7FFF) >> 10) + 112) << 23) | ((hh.astype(np.uint32) & 0x3FF) << 13)
    mh = f.copy(); k3 = _g(15).integers(0, 3, N) == 0; mh[k3] = ie[k3]
    out.append(("f32 mixed with IEEE halves", "float32", mh, None, 0))                        # mixed-width wrapper, kind 3
    out.append(("f32 all IEEE halves", "float32", ie, None, 0))                               # narrowed to 16 bits (0x83)
    out.append(("bf16 delta compact, far", "bfloat16", steps(w, 1.0, 60, 16), w, 1))           # mode 13 on 16-bit values
    out.append(("f32 delta compact, unrelated", "float32", f32_weights(17), f, 1))             # rANS delta (0) or a single form
    sd = steps(f, 1.0, 5000, 18)
    out.append(("f32 short delta compact", "float32", sd[:3000].copy(), f[:3000].copy(), 1))   # rANS delta (0): under 4096 values mode 13 is not tried
    r = _g(13); out.append(("random bytes", "float32", r.integers(0, 1 << 32, N, dtype=np.uint64).astype(np.uint32), None, 1))   # stored (6)
    return out
