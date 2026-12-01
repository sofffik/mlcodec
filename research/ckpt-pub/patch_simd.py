"""16-bit planes: the four plain loops written with SSE2 / NEON (scalar tail and fallback), and an eight-stream decoder
round behind -DPL8=1 for an A/B on the servers. usage: patch_simd.py fdl4.c fdl4_tpl.h"""
import sys
C, T = sys.argv[1], sys.argv[2]
def load(p): return open(p, newline="").read().replace("\r\n", "\n")
def rep(s, a, b):
    assert s.count(a) == 1, (s.count(a), a[:90]); return s.replace(a, b)
m = load(C)
m = rep(m, "#include <stdio.h>\n", "#include <stdio.h>\n#if defined(__SSE2__)\n#include <emmintrin.h>\n#define PL_SSE2 1\n#elif defined(__aarch64__)\n#include <arm_neon.h>\n#define PL_NEON 1\n#endif\n#ifndef PL8\n#define PL8 0                /* 16-bit planes decoder: 1 = eight code streams in flight, 0 = two groups of four */\n#endif\n")
open(C, "w", newline="\n").write(m)

SIMD = r'''/* The four plain loops of the planes coder. Each has an SSE2 and a NEON form and a scalar form for the tail and for other
   machines; all three give the same bytes (little-endian 16-bit lanes). */
/* SINGLE, encode: v = t rotated left by one; coded byte = high byte of v (bits 7..14 of t), raw byte = low byte of v */
static void pl_split16(const uint8_t *restrict T, size_t n, uint8_t *restrict sym, uint8_t *restrict raw)
{
    size_t i = 0;
#if defined(PL_SSE2)
    const __m128i lo = _mm_set1_epi16(0x00FF);
    for (; i + 16 <= n; i += 16) {
        __m128i a = _mm_loadu_si128((const __m128i *)(T + 2 * i)), b = _mm_loadu_si128((const __m128i *)(T + 2 * i + 16));
        a = _mm_or_si128(_mm_slli_epi16(a, 1), _mm_srli_epi16(a, 15)); b = _mm_or_si128(_mm_slli_epi16(b, 1), _mm_srli_epi16(b, 15));
        _mm_storeu_si128((__m128i *)(raw + i), _mm_packus_epi16(_mm_and_si128(a, lo), _mm_and_si128(b, lo)));
        _mm_storeu_si128((__m128i *)(sym + i), _mm_packus_epi16(_mm_srli_epi16(a, 8), _mm_srli_epi16(b, 8)));
    }
#elif defined(PL_NEON)
    for (; i + 16 <= n; i += 16) {
        uint16x8_t a = vreinterpretq_u16_u8(vld1q_u8(T + 2 * i)), b = vreinterpretq_u16_u8(vld1q_u8(T + 2 * i + 16));
        a = vsliq_n_u16(vshrq_n_u16(a, 15), a, 1); b = vsliq_n_u16(vshrq_n_u16(b, 15), b, 1);
        vst1q_u8(raw + i, vuzp1q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b)));
        vst1q_u8(sym + i, vuzp2q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b)));
    }
#endif
    for (; i < n; i++) { uint32_t t = rd16(T, i); sym[i] = (uint8_t)(t >> 7); raw[i] = (uint8_t)((t << 1) | (t >> 15)); }
}
/* SINGLE, decode: the inverse */
static void pl_join16(const uint8_t *restrict sym, const uint8_t *restrict raw, size_t n, uint8_t *restrict T)
{
    size_t i = 0;
#if defined(PL_SSE2)
    for (; i + 16 <= n; i += 16) {
        __m128i s = _mm_loadu_si128((const __m128i *)(sym + i)), r = _mm_loadu_si128((const __m128i *)(raw + i));
        __m128i a = _mm_unpacklo_epi8(r, s), b = _mm_unpackhi_epi8(r, s);
        _mm_storeu_si128((__m128i *)(T + 2 * i), _mm_or_si128(_mm_srli_epi16(a, 1), _mm_slli_epi16(a, 15)));
        _mm_storeu_si128((__m128i *)(T + 2 * i + 16), _mm_or_si128(_mm_srli_epi16(b, 1), _mm_slli_epi16(b, 15)));
    }
#elif defined(PL_NEON)
    for (; i + 16 <= n; i += 16) {
        uint8x16_t s = vld1q_u8(sym + i), r = vld1q_u8(raw + i);
        uint16x8_t a = vreinterpretq_u16_u8(vzip1q_u8(r, s)), b = vreinterpretq_u16_u8(vzip2q_u8(r, s));
        vst1q_u8(T + 2 * i, vreinterpretq_u8_u16(vsriq_n_u16(vshlq_n_u16(a, 15), a, 1)));
        vst1q_u8(T + 2 * i + 16, vreinterpretq_u8_u16(vsriq_n_u16(vshlq_n_u16(b, 15), b, 1)));
    }
#endif
    for (; i < n; i++) { uint32_t b = raw[i]; wr16(T, i, ((b & 1u) << 15) | ((uint32_t)sym[i] << 7) | (b >> 1)); }
}
/* DELTA, encode: z = zigzag(ord(t) - ord(r)) and the class (bits 7..14 of r) of n values */
static void pl_diff16(const uint8_t *restrict T, const uint8_t *restrict R, size_t n, uint32_t *restrict z, uint8_t *restrict cls)
{
    size_t i = 0;
#if defined(PL_SSE2)
    const __m128i m7 = _mm_set1_epi16(0x7FFF), lo = _mm_set1_epi16(0x00FF);
    for (; i + 8 <= n; i += 8) {
        __m128i t = _mm_loadu_si128((const __m128i *)(T + 2 * i)), r = _mm_loadu_si128((const __m128i *)(R + 2 * i));
        __m128i ot = _mm_xor_si128(t, _mm_and_si128(_mm_srai_epi16(t, 15), m7)), orr = _mm_xor_si128(r, _mm_and_si128(_mm_srai_epi16(r, 15), m7));
        __m128i dl = _mm_sub_epi32(_mm_srai_epi32(_mm_unpacklo_epi16(ot, ot), 16), _mm_srai_epi32(_mm_unpacklo_epi16(orr, orr), 16));
        __m128i dh = _mm_sub_epi32(_mm_srai_epi32(_mm_unpackhi_epi16(ot, ot), 16), _mm_srai_epi32(_mm_unpackhi_epi16(orr, orr), 16));
        _mm_storeu_si128((__m128i *)(z + i), _mm_xor_si128(_mm_slli_epi32(dl, 1), _mm_srai_epi32(dl, 31)));
        _mm_storeu_si128((__m128i *)(z + i + 4), _mm_xor_si128(_mm_slli_epi32(dh, 1), _mm_srai_epi32(dh, 31)));
        _mm_storel_epi64((__m128i *)(cls + i), _mm_packus_epi16(_mm_and_si128(_mm_srli_epi16(r, 7), lo), _mm_setzero_si128()));
    }
#elif defined(PL_NEON)
    const uint16x8_t m7 = vdupq_n_u16(0x7FFF);
    for (; i + 8 <= n; i += 8) {
        uint16x8_t t = vreinterpretq_u16_u8(vld1q_u8(T + 2 * i)), r = vreinterpretq_u16_u8(vld1q_u8(R + 2 * i));
        int16x8_t ot = vreinterpretq_s16_u16(veorq_u16(t, vandq_u16(vreinterpretq_u16_s16(vshrq_n_s16(vreinterpretq_s16_u16(t), 15)), m7)));
        int16x8_t orr = vreinterpretq_s16_u16(veorq_u16(r, vandq_u16(vreinterpretq_u16_s16(vshrq_n_s16(vreinterpretq_s16_u16(r), 15)), m7)));
        int32x4_t dl = vsubl_s16(vget_low_s16(ot), vget_low_s16(orr)), dh = vsubl_s16(vget_high_s16(ot), vget_high_s16(orr));
        vst1q_u32(z + i, vreinterpretq_u32_s32(veorq_s32(vshlq_n_s32(dl, 1), vshrq_n_s32(dl, 31))));
        vst1q_u32(z + i + 4, vreinterpretq_u32_s32(veorq_s32(vshlq_n_s32(dh, 1), vshrq_n_s32(dh, 31))));
        vst1_u8(cls + i, vmovn_u16(vshrq_n_u16(r, 7)));
    }
#endif
    for (; i < n; i++) { uint32_t t = rd16(T, i), r = rd16(R, i); int32_t d = pl_ord(t) - pl_ord(r); z[i] = ((uint32_t)d << 1) ^ (uint32_t)(d >> 31); cls[i] = (uint8_t)(r >> 7); }
}
/* DELTA, decode: value = unord(ord(r) + unzigzag(z)), all modulo 2^16 */
static void pl_undiff16(const uint32_t *restrict z, const uint8_t *restrict R, size_t n, uint8_t *restrict T)
{
    size_t i = 0;
#if defined(PL_SSE2)
    const __m128i m7 = _mm_set1_epi16(0x7FFF), one = _mm_set1_epi32(1), zero = _mm_setzero_si128();
    for (; i + 8 <= n; i += 8) {
        __m128i zl = _mm_loadu_si128((const __m128i *)(z + i)), zh = _mm_loadu_si128((const __m128i *)(z + i + 4)), r = _mm_loadu_si128((const __m128i *)(R + 2 * i));
        __m128i dl = _mm_xor_si128(_mm_srli_epi32(zl, 1), _mm_sub_epi32(zero, _mm_and_si128(zl, one))), dh = _mm_xor_si128(_mm_srli_epi32(zh, 1), _mm_sub_epi32(zero, _mm_and_si128(zh, one)));
        __m128i d = _mm_packs_epi32(_mm_srai_epi32(_mm_slli_epi32(dl, 16), 16), _mm_srai_epi32(_mm_slli_epi32(dh, 16), 16));       /* the low 16 bits of each difference */
        __m128i v = _mm_add_epi16(_mm_xor_si128(r, _mm_and_si128(_mm_srai_epi16(r, 15), m7)), d);
        _mm_storeu_si128((__m128i *)(T + 2 * i), _mm_xor_si128(v, _mm_and_si128(_mm_srai_epi16(v, 15), m7)));
    }
#elif defined(PL_NEON)
    const uint16x8_t m7 = vdupq_n_u16(0x7FFF); const uint32x4_t one = vdupq_n_u32(1);
    for (; i + 8 <= n; i += 8) {
        uint32x4_t zl = vld1q_u32(z + i), zh = vld1q_u32(z + i + 4); uint16x8_t r = vreinterpretq_u16_u8(vld1q_u8(R + 2 * i)), d, v;
        uint32x4_t dl = veorq_u32(vshrq_n_u32(zl, 1), vreinterpretq_u32_s32(vnegq_s32(vreinterpretq_s32_u32(vandq_u32(zl, one)))));
        uint32x4_t dh = veorq_u32(vshrq_n_u32(zh, 1), vreinterpretq_u32_s32(vnegq_s32(vreinterpretq_s32_u32(vandq_u32(zh, one)))));
        d = vcombine_u16(vmovn_u32(dl), vmovn_u32(dh));
        v = vaddq_u16(veorq_u16(r, vandq_u16(vreinterpretq_u16_s16(vshrq_n_s16(vreinterpretq_s16_u16(r), 15)), m7)), d);
        vst1q_u8(T + 2 * i, vreinterpretq_u8_u16(veorq_u16(v, vandq_u16(vreinterpretq_u16_s16(vshrq_n_s16(vreinterpretq_s16_u16(v), 15)), m7))));
    }
#endif
    for (; i < n; i++) { uint32_t zz = z[i], r = rd16(R, i), d = (zz >> 1) ^ (0u - (zz & 1)); wr16(T, i, pl_unord((uint32_t)pl_ord(r) + d)); }
}

'''
ROUNDS8 = r'''#if PL8
/* the same rounds with all eight streams in flight */
#define PL_FILL(s) memcpy(&w##s, q[s] + (b[s] >> 3), 8); w##s >>= (b[s] & 7); u##s = 0;
#define PL_D(s) e = t2[w##s & PLM]; memcpy(o##s, &e, 2); o##s += e >> 24; w##s >>= (e >> 16) & 255; u##s += (e >> 16) & 255;
#define PL_S(s) e = t1[w##s & PLM]; o##s[j] = (uint8_t)e; w##s >>= e >> 8; u##s += e >> 8;
static void pl_rounds8(const uint32_t *restrict t2, const uint16_t *restrict t1, int dbl, const uint8_t **lp, const size_t *lim, size_t *bp, uint8_t **op, uint8_t **oe)
{
    for (;;) {
        size_t g = (size_t)-1, k, b[8]; const uint8_t *q[8]; int s;
        for (s = 0; s < 8; s++) { size_t so = (size_t)(oe[s] - op[s]) / (dbl ? 10 : 5), sb = bp[s] < lim[s] ? (lim[s] - bp[s]) / 55 : 0; if (so < g) g = so; if (sb < g) g = sb; b[s] = bp[s]; q[s] = lp[s]; }
        if (g < 2) return;
        {
            uint8_t *o0 = op[0], *o1 = op[1], *o2 = op[2], *o3 = op[3], *o4 = op[4], *o5 = op[5], *o6 = op[6], *o7 = op[7];
            for (k = 0; k < g; k++) {
                uint64_t w0, w1, w2, w3, w4, w5, w6, w7; uint32_t e; unsigned u0, u1, u2, u3, u4, u5, u6, u7; int j;
                PL_FILL(0) PL_FILL(1) PL_FILL(2) PL_FILL(3) PL_FILL(4) PL_FILL(5) PL_FILL(6) PL_FILL(7)
                if (dbl) { for (j = 0; j < 5; j++) { PL_D(0) PL_D(1) PL_D(2) PL_D(3) PL_D(4) PL_D(5) PL_D(6) PL_D(7) } }
                else { for (j = 0; j < 5; j++) { PL_S(0) PL_S(1) PL_S(2) PL_S(3) PL_S(4) PL_S(5) PL_S(6) PL_S(7) } o0 += 5; o1 += 5; o2 += 5; o3 += 5; o4 += 5; o5 += 5; o6 += 5; o7 += 5; }
                b[0] += u0; b[1] += u1; b[2] += u2; b[3] += u3; b[4] += u4; b[5] += u5; b[6] += u6; b[7] += u7;
            }
            op[0] = o0; op[1] = o1; op[2] = o2; op[3] = o3; op[4] = o4; op[5] = o5; op[6] = o6; op[7] = o7;
            for (s = 0; s < 8; s++) bp[s] = b[s];
        }
    }
}
#undef PL_FILL
#undef PL_D
#undef PL_S
#endif
'''
t = load(T)
t = rep(t, "/* codes of n symbols: PSEG stream lengths (u32), then the streams. Four codes go into the bit buffer per store. */", SIMD + "/* codes of n symbols: PSEG stream lengths (u32), then the streams. Four codes go into the bit buffer per store. */")
t = rep(t, "/* Reads the codes section into sym[0..n). First byte: 1 = every symbol is the next byte; 0 = count of code lengths - 1,", ROUNDS8 + "/* Reads the codes section into sym[0..n). First byte: 1 = every symbol is the next byte; 0 = count of code lengths - 1,")
t = rep(t, "    pl_rounds4(t2, t1, dbl, lp, lim, bp, op, oe);\n    pl_rounds4(t2, t1, dbl, lp + 4, lim + 4, bp + 4, op + 4, oe + 4);\n", "#if PL8\n    pl_rounds8(t2, t1, dbl, lp, lim, bp, op, oe);\n#else\n    pl_rounds4(t2, t1, dbl, lp, lim, bp, op, oe);\n    pl_rounds4(t2, t1, dbl, lp + 4, lim + 4, bp + 4, op + 4, oe + 4);\n#endif\n")
t = rep(t, "            for (j = 0; j < mm; j++) { uint32_t t = rd16(Tc, j), r = rd16(Rc, j); int32_t d = pl_ord(t) - pl_ord(r); zc[j] = ((uint32_t)d << 1) ^ (uint32_t)(d >> 31); cc[j] = (uint8_t)(r >> 7); }    /* vectorisable */\n", "            pl_diff16(Tc, Rc, mm, zc, cc);\n")
t = rep(t, "        for (i = 0; i < n; i++) { uint32_t t = rd16(T, i); sym[i] = (uint8_t)(t >> 7); rawd[i] = (uint8_t)((t << 1) | (t >> 15)); }           /* vectorisable */\n", "        pl_split16(T, n, sym, rawd);\n")
t = rep(t, "        for (i = 0; i < n; i++) { uint32_t b = raw[i]; wr16(T, i, ((b & 1u) << 15) | ((uint32_t)sym[i] << 7) | (b >> 1)); }                /* vectorisable */\n", "        pl_join16(sym, raw, n, T);\n")
t = rep(t, "            for (j = 0; j < mm; j++) { uint32_t z = zc[j], r = rd16(Rc, j), d = (z >> 1) ^ (0u - (z & 1)); wr16(Tc, j, pl_unord((uint32_t)pl_ord(r) + d)); }    /* vectorisable */\n", "            pl_undiff16(zc, Rc, mm, Tc);\n")
open(T, "w", newline="\n").write(t); print("vector loops and the eight-stream round are in")
