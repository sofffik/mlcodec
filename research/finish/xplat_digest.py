"""Coded bytes must be the same on every platform: digests of fixed inputs through the installed package.
The inputs are made from integer random numbers only, so every machine builds the same arrays.
usage: python xplat_digest.py"""
import hashlib, platform, sys
import numpy as np
import mlcodec

def cases():
    r = np.random.Generator(np.random.PCG64(20261203)); n = (1 << 20) + 70001
    u = r.integers(0, 1 << 16, n, dtype=np.uint16)
    sign = (u >> 15) << 15; mant = u & 0x3FF; ex = (10 + (r.integers(0, 5, n, dtype=np.uint16))) << 10
    half_bf = (sign | ex | (mant & 0x3F8)).astype(np.uint16)                 # halves that hold bfloat16 numbers: three zero low bits
    half = (sign | ex | mant).astype(np.uint16)                             # true halves
    z = half_bf.copy(); z[r.integers(0, 10, n) == 0] = 0                    # with zeros
    q4 = (sign | ex | (mant & 0x3C0)).astype(np.uint16)                     # four mantissa bits kept
    tgt = (half.astype(np.int32) + r.integers(-2, 3, n)).astype(np.uint16)  # a small step from `half`
    wide = (half_bf.astype(np.uint32) << 16)                                # the same bits as the high half of 32-bit words
    yield "half holding bfloat16", half_bf.view(np.float16), None
    yield "true half", half.view(np.float16), None
    yield "with zeros", z.view(np.float16), None
    yield "four mantissa bits", q4.view(np.float16), None
    yield "delta of small steps", tgt.view(np.float16), half.view(np.float16)
    yield "32-bit words, zero low halves", wide.view(np.float32), None
    e8 = (118 + np.minimum(r.integers(0, 8, n), r.integers(0, 8, n))).astype(np.uint16)       # bfloat16-like: a few exponents, the mantissa leaning low
    m7 = ((r.integers(0, 128, n) * r.integers(0, 128, n)) >> 7).astype(np.uint16)
    bf = (sign | (e8 << 7) | m7).astype(np.int16)
    yield "bfloat16, mantissa depends on nothing but leans low", mlcodec.as_bf16(bf), None

def main():
    h = hashlib.blake2b(digest_size=8); parts = []
    for name, a, ref in cases():
        for level in (0, 1):
            for th in (1, 3):
                c = mlcodec.compress(a, ref, threads=th, level=level)
                bfl = isinstance(a, mlcodec.Bf16Array)
                back = mlcodec.decompress(c, "bfloat16" if bfl else a.dtype, a.shape, ref=ref, threads=th)
                if bfl and not isinstance(back, np.ndarray): back = back.view(__import__("torch").int16).numpy()
                assert np.asarray(back).tobytes() == np.asarray(a).tobytes(), name
                if level == 1 and th == 1: forms = "form %d/%d" % (c[24 + 20 * 2], c[24 + 20 * 2 + 1])
                h.update(c)
            parts.append("%s L%d %d%s" % (name, level, len(c), " " + forms if level == 1 else ""))
    print("XPLAT digest %s | %s %s | %s" % (h.hexdigest(), platform.system(), platform.machine(), "; ".join(parts)))

if __name__ == "__main__":
    main()
