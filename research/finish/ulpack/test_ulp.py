"""Tests of ulp.c (our reimplementation of ULPack from the paper). Plain script: prints PASS lines, exits non-zero on failure.

    python research/finish/ulpack/test_ulp.py            (about half a minute)

1  round trips, three formats x five kinds of pairs x eight sizes, with and without the two encoder options
2  special values (signed zeros, infinities, NaN payloads, subnormals), every pair of them; full-range random bits
3  shared trailing zeros (bfloat16 values stored as float16)
4  the model against an independent numpy calculation: exact number of raw-tail bits, coded sections against the
   ideal cost of the paper's three conditional models
5  the size bound; output buffers that are too small
6  300 damaged or truncated blobs: rejected, or decoded without touching memory outside the buffers. Input, reference
   and output end exactly at a no-access memory page, so an access past the end stops the test.
7  the same bytes on every machine: digest of blobs made from whole-number test data
8  ratios and one-thread speed on the synthetic pairs
"""
import ctypes
import hashlib
import mmap
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ulp  # noqa: E402

L = ulp.load()
FAILS = []
KINDS = {"bfloat16": (16, 7, 0xFF), "float16": (16, 10, 0x1F), "float32": (32, 23, 0xFF)}
SIZES = [1, 2, 255, 256, 257, 65535, 1 << 20, (1 << 20) + 1]
CASES = ["same", "1-2 steps", "tens of steps", "thousands of steps", "unrelated"]


def check(ok, what):
    if not ok:
        FAILS.append(what); print("FAIL", what, flush=True)
    return ok


def utype(w):
    return np.uint16 if w == 16 else np.uint32


def key(u, w):
    """the paper's order-preserving key, on uint64"""
    u = u.astype(np.uint64); h = np.uint64(1 << (w - 1)); mask = np.uint64((1 << w) - 1)
    return np.where(u & h, ~u & mask, u ^ h)


def unkey(k, w):
    h = np.uint64(1 << (w - 1)); mask = np.uint64((1 << w) - 1)
    return np.where(k >= h, k ^ h, ~k & mask).astype(utype(w))


def weights(rng, n, kind):
    """bit patterns of random normal weights * 0.02"""
    f = (rng.standard_normal(n) * 0.02).astype(np.float32)
    if kind == "float32":
        return f.view(np.uint32).copy()
    if kind == "float16":
        return f.astype(np.float16).view(np.uint16).copy()
    return (f.view(np.uint32) >> 16).astype(np.uint16)          # bfloat16: the upper half of float32


def moved(rng, y, kind, case):
    """the reference moved by a number of ordered-integer steps"""
    w = KINDS[kind][0]; n = y.size
    if case == "same":
        return y.copy()
    if case == "unrelated":
        return weights(rng, n, kind)
    if case == "1-2 steps":
        d = rng.integers(-2, 3, n)
    elif case == "tens of steps":
        d = np.rint(rng.standard_normal(n) * 30).astype(np.int64)
    else:
        d = np.rint(rng.standard_normal(n) * 3000).astype(np.int64)
    return unkey((key(y, w).astype(np.int64) + d).astype(np.uint64) & np.uint64((1 << w) - 1), w)


def roundtrip(x, y, kind, flags=0):
    blob = ulp.encode(x, y, kind, flags)
    back = ulp.decode(blob, y)
    return blob, back.tobytes() == x.tobytes() and len(blob) <= ulp.bound(x.dtype.itemsize * 8, x.size)


# ---------------------------------------------------------------- independent model in numpy
def bitlen(z):
    b = np.zeros(z.shape, np.int64)
    for k in range(33):
        b += (z >> np.uint64(k)) != 0
    return b


def cond_bits(ctx, sym):
    """ideal cost in bits of sym coded with one static table per value of ctx"""
    if ctx.size == 0:
        return 0.0
    _, inv = np.unique(ctx, return_inverse=True)
    joint = inv.astype(np.int64) * 64 + sym
    cj = np.unique(joint, return_counts=True)[1].astype(np.float64)
    cc = np.unique(inv, return_counts=True)[1].astype(np.float64)
    return float((cc * np.log2(cc)).sum() - (cj * np.log2(cj)).sum())


def model(x, y, kind, shift=True, noexp=False):
    """(ideal bits of the three coded stages, raw-tail bits, number of contexts with a shift), by the paper's formulas"""
    w, esh, emask = KINDS[kind]
    full = 1 << w; h = full >> 1
    d = (key(x, w).astype(np.int64) - key(y, w).astype(np.int64)) % full
    delta = np.where(d >= h, d - full, d)                           # signed_w
    e = ((y.astype(np.int64) >> esh) & emask) * (0 if noexp else 1)
    nshift = 0
    if shift:
        for ev in np.unique(e):
            sel = e == ev; o = int(np.bitwise_or.reduce(d[sel]))
            s = (o & -o).bit_length() - 1 if o else 0
            if s:
                delta[sel] >>= s; nshift += 1
    z = np.where(delta >= 0, 2 * delta, -2 * delta - 1).astype(np.uint64)
    b = bitlen(z)
    q1 = (z >> np.maximum(b - 2, 0).astype(np.uint64)).astype(np.int64) & 1
    q2 = (z >> np.maximum(b - 3, 0).astype(np.uint64)).astype(np.int64) & 1
    m2 = b >= 2; m3 = b >= 3
    bits = cond_bits(e, b) + cond_bits((e * 64 + b)[m2], q1[m2]) + cond_bits(((e * 64 + b) * 2 + q1)[m3], q2[m3])
    return bits, int(np.maximum(b - 3, 0).sum()), nshift


# ---------------------------------------------------------------- memory that ends at a no-access page
PAGE = mmap.PAGESIZE
if sys.platform == "win32":
    _k = ctypes.WinDLL("kernel32", use_last_error=True)
    _k.VirtualAlloc.restype = ctypes.c_void_p
    _k.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
    _k.VirtualProtect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
    _k.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
else:
    _c = ctypes.CDLL(None, use_errno=True)
    _c.mmap.restype = ctypes.c_void_p
    _c.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    _c.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    _c.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]


class Guarded:
    """nbytes of memory whose last byte is the last byte before a page that may not be read or written"""

    def __init__(self, data=None, nbytes=None):
        n = len(data) if data is not None else nbytes
        self.n = n; self.size = (n + PAGE - 1) // PAGE * PAGE + PAGE
        if sys.platform == "win32":
            self.base = _k.VirtualAlloc(None, self.size, 0x3000, 0x04)
            old = ctypes.c_uint32()
            ok = self.base and _k.VirtualProtect(self.base + self.size - PAGE, PAGE, 0x01, ctypes.byref(old))
        else:
            anon = getattr(mmap, "MAP_ANONYMOUS", getattr(mmap, "MAP_ANON", 0x20))
            self.base = _c.mmap(None, self.size, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_PRIVATE | anon, -1, 0)
            ok = self.base not in (None, ctypes.c_void_p(-1).value) and _c.mprotect(self.base + self.size - PAGE, PAGE, 0) == 0
        if not ok:
            raise OSError("no guarded memory")
        self.addr = self.base + self.size - PAGE - n
        if data is not None and n:
            ctypes.memmove(self.addr, data, n)

    def bytes(self, n=None):
        return ctypes.string_at(self.addr, self.n if n is None else n)

    def free(self):
        if sys.platform == "win32":
            _k.VirtualFree(self.base, 0, 0x8000)
        else:
            _c.munmap(self.base, self.size)


# ---------------------------------------------------------------- 1 round trips
t_start = time.time()
rng = np.random.default_rng(20261203)
bad = 0; count = 0; table = {}
for kind in KINDS:
    w = KINDS[kind][0]
    for n in SIZES:
        y = weights(rng, n, kind)
        for case in CASES:
            x = moved(rng, y, kind, case)
            blob, ok = roundtrip(x, y, kind); count += 1; bad += not ok
            if n == 1 << 20:
                table[kind, case] = (x, y, blob)
            if n in (257, 65535, (1 << 20) + 1):
                for fl in (ulp.NO_SHIFT, ulp.NO_EXP, ulp.NO_SHIFT | ulp.NO_EXP):
                    ok = roundtrip(x, y, kind, fl)[1]; count += 1; bad += not ok
check(bad == 0, "round trips"); print("PASS 1 round trips: %d pairs (3 formats x 5 kinds of pairs x 8 sizes, options)" % count if not bad else "", flush=True)

# plain entry point: W = 16 is bfloat16, W = 32 is float32
ok = True
for kind, w in (("bfloat16", 16), ("float32", 32)):
    x, y, blob = table[kind, "tens of steps"]
    out = np.empty(L.ulp_bound(w, x.size), np.uint8)
    got = L.ulp_encode(w, x.ctypes.data, y.ctypes.data, x.size, out.ctypes.data, out.size)
    ok &= out[:got].tobytes() == blob
    back = np.empty_like(x); ok &= L.ulp_decode(w, out.ctypes.data, got, y.ctypes.data, back.ctypes.data, x.size) == 0 and back.tobytes() == x.tobytes()
    ok &= L.ulp_decode(48 - w, out.ctypes.data, got, y.ctypes.data, back.ctypes.data, x.size) != 0      # wrong width is refused
    ok &= L.ulp_decode(w, out.ctypes.data, got, y.ctypes.data, back.ctypes.data, x.size - 1) != 0       # wrong count is refused
if check(ok and L.ulp_bound(8, 10) == 0 and L.ulp_encode(8, 0, 0, 0, 0, 0) == 0, "plain entry points"):
    print("PASS 1 ulp_encode / ulp_decode (W = 16 -> bfloat16, W = 32 -> float32) give the same bytes as the extended call", flush=True)

# ---------------------------------------------------------------- 2 special values
bad = 0; count = 0
for kind in KINDS:
    w, esh, emask = KINDS[kind]; top = 1 << (w - 1); expo = emask << esh; frac = (1 << esh) - 1
    sp = [0, top, expo, top | expo,                                # +0, -0, +inf, -inf
          expo | 1, expo | frac, top | expo | 1, top | expo | frac, expo | (1 << (esh - 1)), top | expo | (1 << (esh - 1)) | 5,   # NaNs with payloads
          1, frac, top | 1, top | frac,                            # subnormals, smallest and largest, both signs
          expo - 1, top | (expo - 1), 1 << esh, top | (1 << esh),  # largest finite, smallest normal
          (1 << w) - 1, top - 1]
    sp = np.array(sp, utype(w))
    a = np.repeat(sp, sp.size); b = np.tile(sp, sp.size)            # every (target, reference) pair
    for x, y in ((a, b), (b, a), (a, a), (sp, sp[::-1].copy())):
        for fl in (0, ulp.NO_SHIFT, ulp.NO_EXP):
            ok = roundtrip(x, y, kind, fl)[1]; count += 1; bad += not ok
    for n in (1, 7, 1000, 100003):                                  # any bit pattern against any bit pattern
        x = rng.integers(0, 1 << w, n, dtype=np.uint64).astype(utype(w)); y = rng.integers(0, 1 << w, n, dtype=np.uint64).astype(utype(w))
        ok = roundtrip(x, y, kind)[1]; count += 1; bad += not ok
    for v in sp:                                                    # one value
        for u in sp[:6]:
            ok = roundtrip(np.array([v], utype(w)), np.array([u], utype(w)), kind)[1]; count += 1; bad += not ok
    ok = roundtrip(np.zeros(0, utype(w)), np.zeros(0, utype(w)), kind)[1]; count += 1; bad += not ok       # empty tensor
if check(bad == 0, "special values"):
    print("PASS 2 special values: %d pairs (+-0, +-inf, NaN payloads, subnormals, all bit patterns, 0 and 1 values)" % count, flush=True)

# ---------------------------------------------------------------- 3 shared trailing zeros
n = 200000
f = (rng.standard_normal(n) * 0.02).astype(np.float32)
g = (f * (1 + 0.004 * rng.standard_normal(n))).astype(np.float32)
y = ((f.view(np.uint32) >> 16) << 16).view(np.float32).astype(np.float16).view(np.uint16)   # bfloat16 values, stored as float16
x = ((g.view(np.uint32) >> 16) << 16).view(np.float32).astype(np.float16).view(np.uint16)
b1, ok1 = roundtrip(x, y, "float16"); b0, ok0 = roundtrip(x, y, "float16", ulp.NO_SHIFT)
bits, tail, nshift = model(x, y, "float16")
ok = ok1 and ok0 and ulp.stats(b1)["flags"] & 1 and not ulp.stats(b0)["flags"] & 1 and len(b1) < len(b0) and nshift > 0 and (tail + 7) // 8 == ulp.stats(b1)["raw_tail"]
xb, yb, blob = table["bfloat16", "tens of steps"]
if check(ok, "shared trailing zeros"):
    print("PASS 3 shared trailing zeros: bfloat16 values stored as float16, ratio %.4f with the shift, %.4f without; %d contexts shifted"
          % (len(b1) / x.nbytes, len(b0) / x.nbytes, nshift), flush=True)

# ---------------------------------------------------------------- 4 the model against numpy
ok = True; worst = 0.0; lines = []
for kind in KINDS:
    for case in CASES:
        x, y, blob = table[kind, case]
        for fl in (0, ulp.NO_EXP):
            bl = blob if fl == 0 else ulp.encode(x, y, kind, fl)
            st = ulp.stats(bl); bits, tail, nshift = model(x, y, kind, True, fl == ulp.NO_EXP)
            coded = st["lengths"] + st["q1"] + st["q2"] - st["tables"]            # lane states + rANS words
            ideal = bits / 8
            ok &= (tail + 7) // 8 == st["raw_tail"] and ideal - 1 <= coded <= ideal * 1.004 + 200 and bool(st["flags"] & 1) == (nshift > 0)
            if ideal > 1000:
                worst = max(worst, coded / ideal - 1)
            if fl == 0:
                lines.append((kind, case, len(bl) / x.nbytes, st, ideal, coded))
if check(ok, "model against numpy"):
    print("PASS 4 model: raw-tail bits equal an independent numpy calculation in 30 cases; rANS words within %.2f %% of the ideal cost of P(b|e), P(q1|e,b), P(q2|e,b,q1)" % (100 * worst), flush=True)

# ---------------------------------------------------------------- 5 bound and small buffers
ok = True; count = 0
for kind in KINDS:
    w = KINDS[kind][0]; fmt = ulp.KINDS[kind][0]
    for n in (0, 1, 2, 3, 9, 100, 5000):
        for trial in range(3):
            y = rng.integers(0, 1 << w, n, dtype=np.uint64).astype(utype(w))
            x = rng.integers(0, 1 << w, n, dtype=np.uint64).astype(utype(w)) if trial else moved(rng, y, kind, "tens of steps")
            full = ulp.encode(x, y, kind); cap = L.ulp_bound(w, n)
            gx = Guarded(x.tobytes()); gy = Guarded(y.tobytes())
            for c in sorted(set([0, 1, 47, 48, 49, len(full) - 1, len(full), len(full) + 8, len(full) + 100, cap] + [int(v) for v in rng.integers(0, cap + 1, 6)])):
                if c < 0 or c > cap:
                    continue
                go = Guarded(nbytes=c)
                got = L.ulp_encode_ex(fmt, 0, gx.addr, gy.addr, n, go.addr, c); count += 1
                ok &= got == 0 or (got == len(full) and go.bytes(got) == full)
                if c == cap:
                    ok &= got == len(full)
                go.free()
            gx.free(); gy.free()
if check(ok, "bound and small buffers"):
    print("PASS 5 output buffers: %d encodes into buffers of every size up to ulp_bound; too small -> 0, never a write past the end" % count, flush=True)

# ---------------------------------------------------------------- 6 damaged blobs
rej = same = other = 0
base = []
for kind, case, n in (("bfloat16", "tens of steps", 5000), ("float32", "thousands of steps", 3000), ("float16", "1-2 steps", 4001)):
    y = weights(rng, n, kind); x = moved(rng, y, kind, case); base.append((kind, x, y, ulp.encode(x, y, kind)))
base.append(("float16", x := ((weights(rng, 3000, "float16") >> 3) << 3), (y := ((weights(rng, 3000, "float16") >> 3) << 3)), ulp.encode(x, y, "float16")))   # with a shift section
for t in range(300):
    kind, x, y, blob = base[t % len(base)]; w = KINDS[kind][0]; b = bytearray(blob); mode = t % 10
    if mode == 0:
        b = b[:int(rng.integers(0, len(b)))]                                       # truncated anywhere
    elif mode == 1:
        b = b[:int(rng.integers(0, 60))]                                           # truncated inside the header / first table
    elif mode == 2:
        p = int(rng.integers(0, len(b))); b[p] ^= 1 << int(rng.integers(0, 8))     # one bit
    elif mode == 3:
        p = int(rng.integers(8, 48)); b[p] = int(rng.integers(0, 256))             # count, section sizes, tail bits
    elif mode == 4:
        p = int(rng.integers(48, min(len(b), 400))); b[p] = int(rng.integers(0, 256))   # tables
    elif mode == 5:
        for p in rng.integers(0, len(b), 5):
            b[int(p)] = int(rng.integers(0, 256))
    elif mode == 6:
        p = int(rng.integers(0, len(b))); q = min(len(b), p + int(rng.integers(1, 200))); b[p:q] = bytes(q - p)      # zeros
    elif mode == 7:
        b += bytes(rng.integers(0, 256, int(rng.integers(1, 50)), dtype=np.uint8))  # junk appended
    elif mode == 8:
        p = int(rng.integers(0, len(b))); del b[p:p + int(rng.integers(1, 9))]      # bytes removed
    else:
        p = int(rng.integers(16, 48)); b[p:p + 8] = int(rng.integers(0, 1 << 40)).to_bytes(8, "little")              # a huge size field
    gi = Guarded(bytes(b)); gy = Guarded(y.tobytes()); go = Guarded(nbytes=x.nbytes)
    r = L.ulp_decode(w, gi.addr, len(b), gy.addr, go.addr, x.size)
    if r:
        rej += 1
    elif go.bytes() == x.tobytes():
        same += 1
    else:
        other += 1
    gi.free(); gy.free(); go.free()
check(rej + same + other == 300, "damaged blobs")
print("PASS 6 damaged blobs: 300 run to the end with input, reference and output against no-access pages; %d rejected, %d decoded to the right values "
      "(damage in unused padding bits), %d decoded to other values (no checksum in the format)" % (rej, same, other), flush=True)

# ---------------------------------------------------------------- 7 digest for other machines
hsh = hashlib.sha256()
r2 = np.random.default_rng(7)
for kind in KINDS:
    w = KINDS[kind][0]
    for n, spread in ((1, 3), (1000, 3), (70001, 40), (300000, 5000), (300000, 1 << (w - 2))):
        y = r2.integers(0, 1 << w, n, dtype=np.uint64).astype(utype(w))
        y &= utype(w)(~(0x3 << (w - 3)) & ((1 << w) - 1))            # keep exponents in a narrow band, as weights have
        d = r2.integers(-spread, spread + 1, n)
        x = unkey((key(y, w).astype(np.int64) + d).astype(np.uint64) & np.uint64((1 << w) - 1), w)
        for fl in (0, ulp.NO_EXP):
            blob = ulp.encode(x, y, kind, fl); hsh.update(blob)
            check(ulp.decode(blob, y).tobytes() == x.tobytes() and blob == ulp.encode(x, y, kind, fl), "digest round trip")
print("PASS 7 digest of 30 blobs from whole-number test data (must be equal on every machine): %s" % hsh.hexdigest()[:32], flush=True)

# ---------------------------------------------------------------- 8 ratios and speed
print("\nSynthetic pairs, 2^20 values, reference = normal * 0.02. compressed / raw; shares of the blob; rANS words over ideal cost:")
print("  %-9s %-19s %7s %8s %8s %8s" % ("format", "target", "ratio", "raw tail", "tables", "loss"))
for kind, case, ratio, st, ideal, coded in lines:
    tot = st["header"] + st["lengths"] + st["q1"] + st["q2"] + st["raw_tail"]
    print("  %-9s %-19s %7.4f %7.1f%% %7.2f%% %8s" % (kind, case, ratio, 100 * st["raw_tail"] / tot, 100 * (st["tables"] + st["header"]) / tot,
                                                      "%.2f%%" % (100 * (coded / ideal - 1)) if ideal > 1000 else "-"))
print("\nOne thread, this machine, 2^22 values, best of 3 (MB = 10^6 bytes of raw target):")
print("  %-9s %-19s %7s %10s %10s" % ("format", "target", "ratio", "enc MB/s", "dec MB/s"))
n = 1 << 22
for kind in KINDS:
    w = KINDS[kind][0]; y = weights(rng, n, kind)
    for case in ("1-2 steps", "tens of steps", "thousands of steps"):
        x = moved(rng, y, kind, case); cap = L.ulp_bound(w, n); out = np.empty(cap, np.uint8); back = np.empty_like(x); te = td = 1e9
        fmt = ulp.KINDS[kind][0]
        for rep in range(3):
            t = time.perf_counter(); got = L.ulp_encode_ex(fmt, 0, x.ctypes.data, y.ctypes.data, n, out.ctypes.data, cap); te = min(te, time.perf_counter() - t)
            t = time.perf_counter(); r = L.ulp_decode(w, out.ctypes.data, got, y.ctypes.data, back.ctypes.data, n); td = min(td, time.perf_counter() - t)
        check(r == 0 and back.tobytes() == x.tobytes(), "speed round trip")
        print("  %-9s %-19s %7.4f %10.0f %10.0f" % (kind, case, got / x.nbytes, x.nbytes / 1e6 / te, x.nbytes / 1e6 / td), flush=True)

print("\n%s in %.0f s" % ("ALL PASS" if not FAILS else "FAILED: " + ", ".join(sorted(set(FAILS))), time.time() - t_start))
sys.exit(1 if FAILS else 0)
