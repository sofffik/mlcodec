"""Float data that is really whole numbers: the rule is found from the values alone, and only the whole numbers are kept.

    import mlcodec.rules as rules
    blob = rules.encode(a)            # a: float32 / float64
    b = rules.decode(blob)            # byte-identical to a
    print(rules.explain(a))            # what rule was found, or why not

A great deal of published float data is not really float. A star catalogue stores angles in units of 1/1000 mas, a
weather archive stores fields that came from 16-bit GRIB packing, a monitoring exporter stores counter increases
divided by one scrape window. Every value is then `reference + n * step` for a whole n, plus at most a few float steps
of rounding, and coding the n instead of the float is where the factors in this study came from (measured against the
best published coders: Silesia `sao` 2,110,072 bytes against OpenZL's trained 3,516,649 = -40 %; ARCO-ERA5 surface and
pressure-level fields 4.7-8.9 bits a value against 14-26 stored = -56..-72 %; SDSS -60.6 %; server-monitoring rates
-27.6 % against pcodec). Until now that front end lived in the study's own scripts; this is it as part of the package.

How the step is found (each of these three was a failure first):
  * from the smallest gaps between sorted distinct values, ignoring gaps below 1e-9 of the largest value - those are
    float noise, not steps - then by least squares over every gap that is a small multiple of the first guess. A
    one-shot fit is not enough: on `sao` the first estimate is 4.6e-8 off, far too coarse for n up to 8.6e7.
  * anchored at the MEDIAN value and refined outward, doubling the reach. Anchoring at the minimum fails whenever the
    data has a sparse tail.
  * the rounding correction kept as ONE value per level when the data has levels (a packed weather field: every pixel
    on a level holds the same float), and per value otherwise. Near zero a float step is tiny, so a per-pixel
    correction would cost more than the whole numbers.

What it does NOT do: it does not look for a rule per column of a table (the caller passes one column), it does not
split a stream into rows, and it never returns a rule it has not verified by rebuilding the whole input bit for bit.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md).
"""
import struct
import zlib
import numpy as np

from . import compress, decompress, ints

MAGIC = b"FDLRULE1"
VERSION = 3                                    # 2: the integer coder (stream code 201) may carry the whole numbers
                                               # 3: the stream ends with a CRC-32 of the original bytes, checked on decode
_DT = {"float32": 1, "float64": 2}
_DTN = {v: k for k, v in _DT.items()}
NOISE = 1e-9                                   # gaps below this share of the largest value are float noise
MAX_BITS = 40                                  # a rule whose whole numbers need more than this is not worth it


def _ordi(x):
    """floats as sign-magnitude integers, so that a one-step difference is a difference of 1"""
    w = 8 if x.dtype == np.float64 else 4
    v = np.ascontiguousarray(x).view(np.int64 if w == 8 else np.int32).astype(np.int64)
    top = np.int64(0x7FFFFFFFFFFFFFFF if w == 8 else 0x7FFFFFFF)
    return np.where(v < 0, -(v & top) - 1, v)


def _unordi(o, dtype):
    w = 8 if np.dtype(dtype) == np.float64 else 4
    if w == 8:
        u = np.where(o < 0, ((-(o + 1)) | np.uint64(1 << 63).astype(np.int64)) , o)
        return u.astype(np.int64).view(np.float64)
    u = np.where(o < 0, ((-(o + 1)) | 0x80000000) - (1 << 32), o)
    return u.astype(np.int32).view(np.float32)


def detect(a, noise=NOISE, max_bits=MAX_BITS):
    """-> dict(ref, step, n, corr, levels) for a == dtype(ref + n*step) + corr float steps, or None.

    Verified before it is returned: the rule rebuilds every value of `a` bit for bit."""
    v = np.ascontiguousarray(a)
    if v.dtype not in (np.float32, np.float64) or v.size < 16:
        return None
    x = v.astype(np.float64).ravel()
    if not np.isfinite(x).all():
        return None
    u = np.unique(x)
    if len(u) < 8:                             # too few distinct values to find a step from their gaps
        return None
    g = np.diff(u)
    big = max(float(np.abs(u).max()), 1e-300)
    gs = np.sort(g[g > noise * big])
    if len(gs) < 4:
        return None
    anchor = float(u[len(u) // 2])             # the dense middle, not the minimum
    y = x - anchor
    ay = np.abs(y)
    for k in (1, 2, 3, 4):
        st = float(np.median(gs[:50])) / k
        if not st > 0:
            continue
        kk = np.rint(g / st)
        use = (kk >= 1) & (kk <= 16)
        if use.sum() < 4:
            continue
        st = float(g[use] @ kk[use] / (kk[use] @ kk[use]))
        if not st > 0:
            continue
        m, ok = 64.0, True
        while True:                            # refine on the small values first, then ever further out
            sel = ay <= st * m
            n = np.rint(y[sel] / st)
            if (n != 0).any():
                st = float(y[sel] @ n / (n @ n))
            if sel.all():
                break
            m *= 2
            if m > 2.0 ** 40 or not st > 0:
                ok = False
                break
        if not ok:
            continue
        n = np.rint(y / st)
        if np.abs(y / st - n).max() > 0.25:    # not a grid
            continue
        A = np.vstack([n, np.ones_like(n)]).T  # joint refit of step and reference
        (s2, r2), *_ = np.linalg.lstsq(A, x, rcond=None)
        if not s2 > 0:
            continue
        n = np.rint((x - r2) / s2)
        r2 = float(r2 + n.min() * s2)
        n = (n - n.min()).astype(np.int64)
        if int(n.max()).bit_length() > max_bits:
            continue
        # Two forms of the same rule. The offset form fits data that is genuinely shifted (a packed weather field,
        # 250.0 + n*0.0017). The plain form fits data that was COMPUTED as a whole number times a unit (a star
        # catalogue angle), where fl(n*s) is the stored value bit for bit while fl(R + n*s) is a few hundred thousand
        # ulps away - at float64 a fitted reference is never accurate enough, and the correction then costs more than
        # the whole numbers do.
        forms = [(float(r2), n)]
        n0 = np.rint(x / s2)
        if np.abs(x / s2 - n0).max() < 0.25 and 0 <= n0.min() and int(n0.max()).bit_length() <= max_bits:
            forms.append((0.0, n0.astype(np.int64)))
        out = None
        for (rr, nn) in forms:
            pred = (rr + nn * float(s2)).astype(v.dtype) if rr else (nn * float(s2)).astype(v.dtype)
            d = _ordi(v.ravel()) - _ordi(pred)
            cands = [(d, False)]
            if int(nn.max()) + 1 <= 4 * nn.size:    # the correction is often a function of n alone: keep it per level
                tab = np.zeros(int(nn.max()) + 1, np.int64)
                tab[nn] = d
                if (tab[nn] == d).all():
                    cands.insert(0, (tab, True))
            for corr, levels in cands:
                back = _unordi(_ordi(pred) + (corr[nn] if levels else corr), v.dtype)
                if not np.array_equal(back.view(np.uint8), v.ravel().view(np.uint8)):
                    continue                        # the rule does not rebuild the input: not a rule
                cost = (int(np.abs(corr).max()).bit_length() + 1) * corr.size + (0 if levels else 0)
                if out is None or cost < out[0]:
                    out = (cost, {"ref": rr, "step": float(s2), "n": nn, "corr": corr, "levels": levels})
        if out is not None:
            return out[1]
    return None


def _ints(a):
    """an integer stream through the codec's own 16- or 32-bit path (the bit patterns, exactly as the checkpoints do)"""
    lo, hi = int(a.min(initial=0)), int(a.max(initial=0))
    if -32768 <= lo and hi <= 32767:
        return 16, a.astype(np.int16)
    if -2147483648 <= lo and hi <= 2147483647:
        return 32, a.astype(np.int32)
    return 64, a.astype(np.int64)


def _zig(a):
    """signed -> unsigned, small values first. In uint64: an ordinary int64 shift overflows for anything above 2^62,
    and a zigzag that comes out negative made the width below look like one bit, which packed the stream away. The
    packer is verified before it is used (_code) because that defect was silent."""
    v = np.ascontiguousarray(a, np.int64)
    return (v.astype(np.uint64) << np.uint64(1)) ^ (v >> np.int64(63)).astype(np.uint64)


def _unzig(z):
    z = np.ascontiguousarray(z, np.uint64)
    return (z >> np.uint64(1)).astype(np.int64) ^ -((z & np.uint64(1)).astype(np.int64))


def _pack(z, bits):
    """whole numbers 0..2^bits-1 packed into exactly `bits` bits each, in chunks so nothing large is held"""
    sh = np.arange(bits - 1, -1, -1, dtype=np.uint64)
    out = []
    step = 1 << 20
    for i in range(0, z.size, step):
        c = np.ascontiguousarray(z[i:i + step], np.uint64)
        m = ((c[:, None] >> sh[None, :]) & np.uint64(1)).astype(np.uint8)
        out.append(np.packbits(m.ravel()).tobytes())
    return b"".join(out)


def _unpack(blob, n, bits):
    z = np.empty(n, np.uint64)
    sh = np.arange(bits - 1, -1, -1, dtype=np.uint64)
    step = 1 << 20
    p = 0
    for i in range(0, n, step):
        m = min(step, n - i)
        nb = (m * bits + 7) // 8
        if p + nb > len(blob):
            raise ValueError("rule stream: the packed whole numbers are shorter than the array")
        b = np.unpackbits(np.frombuffer(blob, np.uint8, nb, p))[:m * bits].reshape(m, bits).astype(np.uint64)
        z[i:i + m] = (b << sh[None, :]).sum(axis=1, dtype=np.uint64)
        p += nb
    return z


BLK = 256


def _pack_blk(z, blk=BLK):
    """every block of `blk` values packed at its OWN width: one byte of width a block, then that block's bits.

    A gridded field recovered to whole numbers is smooth, so its differences are small nearly everywhere and large in
    a few places (a coastline, a storm). One width for the whole stream pays the worst case everywhere: measured on
    real ERA5 sea-level pressure, 17.0 bits a value where the archive itself spends 16.7. Per block the overhead is
    0.03 bits a value and the worst case is paid only where it happens."""
    nb = -(-z.size // blk)
    w = np.zeros(nb, np.uint8)
    pay = []
    for i in range(nb):
        c = z[i * blk:(i + 1) * blk]
        bits = max(1, int(c.max(initial=0)).bit_length())
        w[i] = bits
        pay.append(_pack(c, bits))
    return w.tobytes() + b"".join(pay)


def _unpack_blk(blob, n, blk=BLK):
    nb = -(-n // blk)
    if len(blob) < nb:
        raise ValueError("rule stream: the block widths are missing")
    w = np.frombuffer(blob, np.uint8, nb)
    z = np.empty(n, np.uint64)
    p = nb
    for i in range(nb):
        m = min(blk, n - i * blk)
        bits = int(w[i])
        if not 1 <= bits <= 64:
            raise ValueError("rule stream: block width %d" % bits)
        nby = (m * bits + 7) // 8
        if p + nby > len(blob):
            raise ValueError("rule stream: a packed block runs past the end")
        z[i * blk:i * blk + m] = _unpack(blob[p:p + nby], m, bits)
        p += nby
    return z


def _code(a, level, threads, stride=0):
    """an integer stream, whichever is smallest: the codec's own 16/32-bit path on the words (as the checkpoints do),
    the values zigzagged and packed at one width, or packed at a width per block of 256, OR the integer coder itself
    (stream code 201, `mlcodec.ints`, `src_c/fdli.c`, own predictors / tokens / contexts; on a correction stream of
    zeros and +-1 it spends about 1 bit a value, not 3.7), OR bit packing; the shortest is kept. Bit packing is the
    cheap floor, and this is what keeps this front end ahead of xz."""
    w, s = _ints(a)
    if w == 16:
        cand = [(16, compress(s.view(np.float16), level=level, threads=threads))]
    elif w == 32:
        cand = [(32, compress(s.view(np.float32), level=level, threads=threads))]
    else:
        cand = [(64, compress(s.view(np.float32), level=level, threads=threads))]
    z = _zig(a)
    bits = max(1, int(z.max(initial=0)).bit_length()) if a.size else 1
    exp = np.ascontiguousarray(a, np.int64)
    if bits < w:                                    # one width for the stream
        blob = _pack(z, bits)
        if np.array_equal(_unzig(_unpack(blob, a.size, bits)), exp):
            cand.append((128 + bits, blob))
    if a.size > BLK:                                # a width per block
        blob = _pack_blk(z)
        if np.array_equal(_unzig(_unpack_blk(blob, a.size)), exp):
            cand.append((200, blob))
    if ints.available() and a.size:                 # the integer coder: its own predictors, tokens and contexts
        lo, hi = int(a.min()), int(a.max())
        nd = np.int32 if -2147483648 <= lo and hi <= 2147483647 else np.int64
        cand.append((201, bytes([4 if nd is np.int32 else 8]) + ints.encode(a.astype(nd), stride=stride, threads=threads)))
    return min(cand, key=lambda c: len(c[1]))


def _uncode(w, blob, n, threads):
    if w == 201:
        if not blob or blob[0] not in (4, 8): raise ValueError("rule stream: bad integer width")
        return ints.decode(blob[1:], np.int32 if blob[0] == 4 else np.int64, (n,), threads).astype(np.int64)
    if w == 200:
        return _unzig(_unpack_blk(blob, n))                       # a width per block of 256
    if w >= 128:
        return _unzig(_unpack(blob, n, w - 128))                  # one width, 1..64, so w is 129..192
    if w == 16:
        return np.asarray(decompress(blob, "float16", (n,), threads=threads)).view(np.int16).astype(np.int64)
    if w == 32:
        return np.asarray(decompress(blob, "float32", (n,), threads=threads)).view(np.int32).astype(np.int64)
    return np.asarray(decompress(blob, "float32", (2 * n,), threads=threads)).view(np.int64)


def _predict(n, shape, kind):
    """0: the whole numbers as they are. 1: the difference to the previous one.

    Only these two are applied here. The study's ERA5 numbers used a 2-D median predictor (LOCO-I) on the recovered
    field (4.66-8.85 bits a value); through stream code 201 with a row length (`stride`), `fdli`'s row predictors,
    including LOCO-I, apply to the whole numbers in C (`src_c/fdli.c`); `_code` passes `stride` for kind 0."""
    if kind == 1:
        return np.diff(n, prepend=n[:1] * 0)
    return n


def _unpredict(r, shape, kind):
    if kind == 1:
        return np.cumsum(r)
    return r


def encode(a, level=1, threads=None, noise=NOISE):
    """float32 / float64 -> bytes. The rule, the whole numbers and the rounding correction. Exact, or a plain
    fallback (the values coded as they are) when no rule holds."""
    shape = np.shape(a)                            # before ascontiguousarray, which turns a 0-d array into shape (1,)
    v = np.ascontiguousarray(a).reshape(shape if shape else (1,))
    if str(v.dtype) not in _DT:
        raise TypeError("mlcodec.rules handles float32 and float64; got %s" % v.dtype)
    head = MAGIC + struct.pack("<BBB", VERSION, _DT[str(v.dtype)], len(shape)) + b"".join(struct.pack("<Q", s) for s in shape)
    tail = struct.pack("<I", zlib.crc32(v.tobytes()) & 0xFFFFFFFF)   # of the original bytes: any damaged part shows on decode
    if v.size == 0:
        return head + struct.pack("<BBB", 0, 0, 0) + struct.pack("<Q", 0) + tail
    r = detect(v, noise=noise)
    if r is None:
        w, blob = _code(_ordi(v.ravel()), level, threads)
        return head + struct.pack("<BBB", 0, w, 0) + struct.pack("<Q", len(blob)) + blob + tail
    n = r["n"]
    best = None
    row = shape[-1] if len(shape) >= 2 else 0   # a grid: the integer coder predicts from the row above as well
    for kind in (0, 1):
        w, blob = _code(_predict(n, shape, kind), level, threads, row if kind == 0 else 0)
        if best is None or len(blob) < len(best[2]):
            best = (kind, w, blob)
    kind, w, blob = best
    corr = r["corr"]
    cw, cblob = _code(corr, level, threads)
    cdiff = 0
    if r["levels"]:                            # a table indexed by n is a staircase: its difference is zero almost everywhere
        dw, dblob = _code(np.diff(corr, prepend=np.zeros(1, np.int64)), level, threads)
        if len(dblob) < len(cblob): cw, cblob, cdiff = dw, dblob, 1
    return (head + struct.pack("<BBB", 1, w, kind) + struct.pack("<ddQBQQ", r["ref"], r["step"], len(blob), cw, len(cblob), r["corr"].size)
            + bytes([(1 if r["levels"] else 0) | (2 * cdiff)]) + blob + cblob + tail)


def decode(blob, threads=None):
    """bytes from encode() -> the original array, bit for bit. A version-3 stream is checked against the CRC-32 of the
    original bytes it ends with: a damaged stream raises ValueError instead of returning other values."""
    b = memoryview(blob)
    if len(b) < 11 or bytes(b[:8]) != MAGIC:
        raise ValueError("not an mlcodec rule stream")
    ver = b[8]
    if ver not in (1, 2, VERSION):
        raise ValueError("rule stream version %d: this build reads versions 1 to %d" % (ver, VERSION))
    if ver < 3:
        return _decode_body(b, threads)
    if len(b) < 15:
        raise ValueError("rule stream: truncated")
    try:
        out = _decode_body(b[:-4], threads)
    except ValueError:
        raise
    except Exception as e:                         # a damaged length or code makes numpy / struct fail in many ways
        raise ValueError("rule stream: damaged data (%s)" % type(e).__name__)
    if zlib.crc32(np.ascontiguousarray(out).tobytes()) & 0xFFFFFFFF != struct.unpack("<I", bytes(b[-4:]))[0]:
        raise ValueError("rule stream: checksum mismatch of the decoded values")
    return out


def _decode_body(b, threads=None):
    ver, dt, nd = struct.unpack("<BBB", b[8:11])
    if dt not in _DTN:
        raise ValueError("rule stream: unknown dtype code %d" % dt)
    if nd > 32 or len(b) < 11 + 8 * nd + 3:
        raise ValueError("rule stream: truncated")
    p = 11
    shape = tuple(struct.unpack("<Q", b[p + 8 * i:p + 8 * i + 8])[0] for i in range(nd))
    p += 8 * nd
    dtype = _DTN[dt]
    size = int(np.prod(shape, dtype=np.int64))     # the product of no dimensions is 1: a 0-d array holds one value
    if size > 1 << 40:
        raise ValueError("rule stream: damaged shape")
    has, w, kind = struct.unpack("<BBB", b[p:p + 3])
    p += 3
    if not has:
        ln, = struct.unpack("<Q", b[p:p + 8])
        p += 8
        if size == 0:
            return np.zeros(shape, dtype)
        o = _uncode(w, bytes(b[p:p + ln]), size, threads)
        return _unordi(o, dtype).reshape(shape)
    ref, step, ln, cw, cln, csize = struct.unpack("<ddQBQQ", b[p:p + 8 + 8 + 8 + 1 + 8 + 8])
    p += 8 + 8 + 8 + 1 + 8 + 8
    flags = b[p]
    levels, cdiff = bool(flags & 1), bool(flags & 2)
    if flags & ~3: raise ValueError("rule stream: unknown flags %d" % flags)
    p += 1
    n = _unpredict(_uncode(w, bytes(b[p:p + ln]), size, threads), shape, kind)
    p += ln
    corr = _uncode(cw, bytes(b[p:p + cln]), csize, threads)
    if cdiff: corr = np.cumsum(corr)
    pred = (ref + n.astype(np.float64) * step).astype(dtype)
    return _unordi(_ordi(pred) + (corr[n] if levels else corr), dtype).reshape(shape)


def explain(a, noise=NOISE):
    """one line: the rule found and what it costs, or why there is none"""
    v = np.ascontiguousarray(a)
    r = detect(v, noise=noise)
    if r is None:
        return "no whole-number rule: the values do not sit on one grid (or there are too few of them)"
    n = r["n"]
    bits = int(n.max()).bit_length()
    nz = float(np.mean(r["corr"] != 0))
    return ("value = %.17g + n * %.17g, n in 0..%d (%d bits of %d stored); rounding correction %s, %.2f %% of them nonzero"
            % (r["ref"], r["step"], n.max(), bits, 8 * v.dtype.itemsize, "one per level" if r["levels"] else "one per value", 100 * nz))
