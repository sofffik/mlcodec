"""16-bit planes, delta: (1) the quotient / raw-value step runs 8 values at a time with AVX2 (chosen at run time) or 4 with
NEON; (2) the code table comes from the sample, so the main pass keeps no histogram: a quotient the sample never saw goes
to the side list like any large one; (3) the bit-packing loops also get a BMI2 build on x86. The format does not change.
usage: patch_avx.py fdl4.c fdl4_tpl.h"""
import sys
C, T = sys.argv[1], sys.argv[2]
def load(p): return open(p, newline="").read().replace("\r\n", "\n")
def cut(s, start, end, new):
    a = s.index(start); b = s.index(end, a); return s[:a] + new + s[b:]
def rep(s, a, b):
    assert s.count(a) == 1, (s.count(a), a[:90]); return s.replace(a, b)

m = load(C)
m = rep(m, "#if defined(__SSE2__)\n#include <emmintrin.h>\n#define PL_SSE2 1\n", '''#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define PL_X86 1             /* AVX2 / BMI2 builds of a few loops, chosen at run time; FDL4_SCALAR=1 in the environment turns them off */
static int pl_cpu_state = -1;
static int pl_cpu(void)
{
    int v = __atomic_load_n(&pl_cpu_state, __ATOMIC_RELAXED);
    if (v < 0) { __builtin_cpu_init(); v = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("bmi2") && !getenv("FDL4_SCALAR"); __atomic_store_n(&pl_cpu_state, v, __ATOMIC_RELAXED); }
    return v;
}
#endif
#if defined(__SSE2__)
#include <emmintrin.h>
#define PL_SSE2 1
''')
open(C, "w", newline="\n").write(m)

QUOT = r'''/* DELTA, encode: coded byte (the quotient, or PESC when it is above qmax) and masked raw value of n values;
   kv = mask of k bits << 8 | k for each value */
static void pl_quot_c(const uint32_t *restrict z, const uint32_t *restrict kv, size_t i, size_t n, uint32_t qmax, uint8_t *restrict sym, uint32_t *restrict rawv)
{
    for (; i < n; i++) { uint32_t v = kv[i], q = z[i] >> (v & 255); sym[i] = (uint8_t)(q > qmax ? PESC : q); rawv[i] = z[i] & (v >> 8); }
}
#if defined(PL_X86)
__attribute__((target("avx2")))
static void pl_quot_avx2(const uint32_t *restrict z, const uint32_t *restrict kv, size_t n, uint32_t qmax, uint8_t *restrict sym, uint32_t *restrict rawv)
{
    size_t i = 0; const __m256i c255 = _mm256_set1_epi32(255), vq = _mm256_set1_epi32((int)qmax), ve = _mm256_set1_epi32(PESC);
    const __m256i pick = _mm256_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    for (; i + 8 <= n; i += 8) {
        __m256i zz = _mm256_loadu_si256((const __m256i *)(z + i)), v = _mm256_loadu_si256((const __m256i *)(kv + i));
        __m256i q = _mm256_srlv_epi32(zz, _mm256_and_si256(v, c255)); uint32_t a, b;
        q = _mm256_shuffle_epi8(_mm256_blendv_epi8(q, ve, _mm256_cmpgt_epi32(q, vq)), pick);
        _mm256_storeu_si256((__m256i *)(rawv + i), _mm256_and_si256(zz, _mm256_srli_epi32(v, 8)));
        a = (uint32_t)_mm_cvtsi128_si32(_mm256_castsi256_si128(q)); b = (uint32_t)_mm_cvtsi128_si32(_mm256_extracti128_si256(q, 1));
        memcpy(sym + i, &a, 4); memcpy(sym + i + 4, &b, 4);
    }
    pl_quot_c(z, kv, i, n, qmax, sym, rawv);
}
#endif
static void pl_quot(const uint32_t *restrict z, const uint32_t *restrict kv, size_t n, uint32_t qmax, uint8_t *restrict sym, uint32_t *restrict rawv)
{
#if defined(PL_X86)
    if (pl_cpu()) { pl_quot_avx2(z, kv, n, qmax, sym, rawv); return; }
    pl_quot_c(z, kv, 0, n, qmax, sym, rawv);
#elif defined(PL_NEON)
    size_t i = 0; const uint32x4_t c255 = vdupq_n_u32(255), vq = vdupq_n_u32(qmax), ve = vdupq_n_u32(PESC);
    for (; i + 4 <= n; i += 4) {
        uint32x4_t zz = vld1q_u32(z + i), v = vld1q_u32(kv + i);
        uint32x4_t q = vshlq_u32(zz, vnegq_s32(vreinterpretq_s32_u32(vandq_u32(v, c255)))); uint16x4_t q16;
        q = vbslq_u32(vcgtq_u32(q, vq), ve, q); q16 = vmovn_u32(q);
        vst1q_u32(rawv + i, vandq_u32(zz, vshrq_n_u32(v, 8)));
        vst1_lane_u32((uint32_t *)(void *)(sym + i), vreinterpret_u32_u8(vmovn_u16(vcombine_u16(q16, q16))), 0);
    }
    pl_quot_c(z, kv, i, n, qmax, sym, rawv);
#else
    pl_quot_c(z, kv, 0, n, qmax, sym, rawv);
#endif
}
/* DELTA, encode: the raw values of one chunk appended to the bit stream, three values per store. On x86 the same loop is
   also built with BMI2 (a shift by a variable count is then one micro-operation instead of three). */
typedef struct { uint64_t acc; unsigned nb; size_t pos; } PlBits;
#define PL_PACK_BODY \
    uint64_t acc = st->acc; unsigned nb = st->nb; size_t pos = st->pos, j; \
    for (j = 0; j + 3 <= n; j += 3) { \
        acc |= (uint64_t)rawv[j] << nb; nb += kv[j] & 255; acc |= (uint64_t)rawv[j + 1] << nb; nb += kv[j + 1] & 255; acc |= (uint64_t)rawv[j + 2] << nb; nb += kv[j + 2] & 255; \
        memcpy(dst + pos, &acc, 8); pos += nb >> 3; acc >>= (nb & 56); nb &= 7; } \
    for (; j < n; j++) { acc |= (uint64_t)rawv[j] << nb; nb += kv[j] & 255; memcpy(dst + pos, &acc, 8); pos += nb >> 3; acc >>= (nb & 56); nb &= 7; } \
    st->acc = acc; st->nb = nb; st->pos = pos;
static void pl_pack_c(const uint32_t *restrict rawv, const uint32_t *restrict kv, size_t n, uint8_t *restrict dst, PlBits *st) { PL_PACK_BODY }
#if defined(PL_X86)
__attribute__((target("bmi2"))) static void pl_pack_bmi2(const uint32_t *restrict rawv, const uint32_t *restrict kv, size_t n, uint8_t *restrict dst, PlBits *st) { PL_PACK_BODY }
#endif
/* DELTA, decode: z of one chunk from the coded bytes and the raw bits. k depends on the reference only, so the bit position
   does not wait for the code streams. A value takes at most 16 bits: unchecked stretches while that many are left, one checked
   value otherwise. Non-zero when the raw plane is too short. */
#define PL_RAWZ_BODY \
    size_t pos = *posp, j; \
    for (j = 0; j < n;) { \
        size_t g = (lim - pos) / 16, end; \
        if (g > n - j) g = n - j; \
        if (!g) { uint32_t v = km[(rd16(Rc, j) >> 7) & 255], mk = v >> 8, w; if (pos + (v & 255) > lim) return 1; memcpy(&w, raw + (pos >> 3), 4); zc[j] = (uint32_t)sy[j] * (mk + 1) + ((w >> (pos & 7)) & mk); pos += v & 255; j++; continue; } \
        for (end = j + g; j < end; j++) { uint32_t v = km[(rd16(Rc, j) >> 7) & 255], mk = v >> 8, w; memcpy(&w, raw + (pos >> 3), 4); zc[j] = (uint32_t)sy[j] * (mk + 1) + ((w >> (pos & 7)) & mk); pos += v & 255; } \
    } \
    *posp = pos; return 0;
static int pl_rawz_c(const uint8_t *restrict Rc, const uint8_t *restrict sy, size_t n, const uint32_t *restrict km, const uint8_t *restrict raw, size_t lim, size_t *posp, uint32_t *restrict zc) { PL_RAWZ_BODY }
#if defined(PL_X86)
__attribute__((target("bmi2"))) static int pl_rawz_bmi2(const uint8_t *restrict Rc, const uint8_t *restrict sy, size_t n, const uint32_t *restrict km, const uint8_t *restrict raw, size_t lim, size_t *posp, uint32_t *restrict zc) { PL_RAWZ_BODY }
#endif

'''
t = load(T)
t = rep(t, "/* codes of n symbols: PSEG stream lengths (u32), then the streams. Four codes go into the bit buffer per store. */", QUOT + "/* codes of n symbols: PSEG stream lengths (u32), then the streams. Four codes go into the bit buffer per store. */")
# ---- encoder: sample gives the delta code table
t = rep(t, "    uint8_t *restrict sym = S->sym; uint32_t (*restrict hs)[64][NS] = S->hs; uint32_t h[NS]; uint8_t lens[NS], kt[256];\n    size_t i, o = 0, ne = 0; int delta = 0, c, used = 0, na = 1;",
           "    uint8_t *restrict sym = S->sym; uint32_t (*restrict hs)[64][NS] = S->hs; uint32_t h[NS], qmax = 0; uint8_t lens[NS], dlens[PESC + 1], kt[256];\n    size_t i, o = 0, ne = 0; int delta = 0, c, used = 0, na = 1;")
t = rep(t, '''        for (j = 0; j < m; j++) { unsigned k = kt[es[j]]; uint32_t q = zs[j] >> k; q = q > PESC ? PESC : q; h[q]++; rawbits += k; nesc += q == PESC; }
        cd = huff_lengths(h, PESC + 1, HMAXS, lens) + rawbits + 17 * nesc; ce = (cost_row(h, PESC + 1) >> 16) + rawbits + 17 * nesc;
''', '''        for (j = 0; j < m; j++) { unsigned k = kt[es[j]]; uint32_t q = zs[j] >> k; q = q > PESC ? PESC : q; h[q]++; rawbits += k; nesc += q == PESC; }
        ce = (cost_row(h, PESC + 1) >> 16) + rawbits + 17 * nesc;
        {   /* the code table of the block comes from this sample: every quotient up to the largest one seen gets a code, the
               side-list symbol always has one, and the main pass sends anything above qmax to the side list */
            uint32_t hsm[PESC + 1];
            for (c = 0; c < PESC; c++) if (h[c]) qmax = (uint32_t)c;
            for (c = 0; c <= PESC; c++) hsm[c] = (uint32_t)c <= qmax ? (h[c] ? h[c] : 1) : 0;
            hsm[PESC] = h[PESC] + 1;
            huff_lengths(hsm, PESC + 1, HMAXS, dlens);
            cd = rawbits + 17 * nesc;
            for (c = 0; c <= PESC; c++) cd += (uint64_t)h[c] * dlens[c];
        }
''')
t = cut(t, "    for (c = 0; c < 4; c++) memset(hs[c][0], 0, sizeof(hs[c][0]));\n    if (delta) {", "    } else {\n        uint8_t *restrict rawd = out + 1;", r'''    if (delta) {
        uint32_t km[256], zc[PCH], kvc[PCH], rawc[PCH], ne32, rl; uint8_t cc[PCH]; uint8_t *restrict rawd = out + 265, *restrict side = (uint8_t *)S->words;
        size_t emax = n / 64 + 16, spos = 0, i0; uint64_t sacc = 0; unsigned snb = 0; PlBits bits = { 0, 0, 0 };
        for (c = 0; c < 256; c++) km[c] = ((1u << kt[c]) - 1) << 8 | kt[c];     /* mask of k bits << 8 | k */
        for (i0 = 0; i0 < n; i0 += PCH) {
            size_t mm = n - i0 < PCH ? n - i0 : PCH, j; const uint8_t *restrict Tc = T + 2 * i0, *restrict Rc = R + 2 * i0; uint8_t *restrict sy = sym + i0, *p;
            pl_diff16(Tc, Rc, mm, zc, cc);
            for (j = 0; j < mm; j++) kvc[j] = km[cc[j]];
            pl_quot(zc, kvc, mm, qmax, sy, rawc);
            for (p = sy; (p = (uint8_t *)memchr(p, PESC, (size_t)(sy + mm - p))) != NULL; p++) {      /* the whole z of these values goes to the side list */
                if (ne == emax) return 0;
                sacc |= (uint64_t)zc[p - sy] << snb; snb += 17; memcpy(side + spos, &sacc, 8); spos += snb >> 3; sacc >>= (snb & 56); snb &= 7; ne++;
            }
#if defined(PL_X86)
            if (pl_cpu()) pl_pack_bmi2(rawc, kvc, mm, rawd, &bits); else
#endif
            pl_pack_c(rawc, kvc, mm, rawd, &bits);
        }
        if (bits.nb) { memcpy(rawd + bits.pos, &bits.acc, 8); bits.pos++; }
        if (snb) { memcpy(side + spos, &sacc, 8); spos++; }
        out[0] = 8; memcpy(out + 1, kt, 256); ne32 = (uint32_t)ne; memcpy(out + 257, &ne32, 4); rl = (uint32_t)bits.pos; memcpy(out + 261, &rl, 4);
        o = 265 + bits.pos; memcpy(out + o, side, spos); o += spos;
        memset(lens, 0, NS); memcpy(lens, dlens, PESC + 1); na = PESC + 1; used = 2;
''')
t = rep(t, "        uint8_t *restrict rawd = out + 1; uint32_t *restrict h0 = hs[0][0], *restrict h1 = hs[1][0], *restrict h2 = hs[2][0], *restrict h3 = hs[3][0];\n",
           "        uint8_t *restrict rawd = out + 1; uint32_t *restrict h0 = hs[0][0], *restrict h1 = hs[1][0], *restrict h2 = hs[2][0], *restrict h3 = hs[3][0];\n        for (c = 0; c < 4; c++) memset(hs[c][0], 0, sizeof(hs[c][0]));\n")
t = rep(t, '''        out[0] = 7; o = 1 + n;
    }
    for (c = 0; c < NS; c++) { h[c] = hs[0][0][c] + hs[1][0][c] + hs[2][0][c] + hs[3][0][c]; if (h[c]) { used++; na = c + 1; } }
    if (used > 1) {
        uint64_t hb = huff_lengths(h, NS, HMAXS, lens), rb = cost_row(h, NS) >> 16;
        if (!delta && hb * 100 > rb * 103 + n) return 0;                        /* same rule for SINGLE, on the whole block */
        huff_codes(lens, NS, S->hc[0]);''', '''        out[0] = 7; o = 1 + n;
        for (c = 0; c < NS; c++) { h[c] = hs[0][0][c] + hs[1][0][c] + hs[2][0][c] + hs[3][0][c]; if (h[c]) { used++; na = c + 1; } }
        if (used > 1) {
            uint64_t hb = huff_lengths(h, NS, HMAXS, lens), rb = cost_row(h, NS) >> 16;
            if (hb * 100 > rb * 103 + n) return 0;                              /* same rule for SINGLE, on the whole block */
        }
    }
    if (used > 1) {
        huff_codes(lens, NS, S->hc[0]);''')
# ---- decoder: raw loop through the dispatching function
t = cut(t, "            /* raw bits: k depends on the reference only, so the bit position does not wait for the code streams. A value takes\n", "            if (left) { const uint8_t *p = sy, *pe = sy + mm;", '''#if defined(PL_X86)
            if (pl_cpu() ? pl_rawz_bmi2(Rc, sy, mm, km, raw, lim, &pos, zc) : pl_rawz_c(Rc, sy, mm, km, raw, lim, &pos, zc)) return 1;
#else
            if (pl_rawz_c(Rc, sy, mm, km, raw, lim, &pos, zc)) return 1;
#endif
''')
t = rep(t, "            size_t mm = n - i0 < PCH ? n - i0 : PCH, j; const uint8_t *restrict Rc = R + 2 * i0, *restrict sy = sym + i0; uint8_t *restrict Tc = T + 2 * i0;", "            size_t mm = n - i0 < PCH ? n - i0 : PCH; const uint8_t *restrict Rc = R + 2 * i0, *restrict sy = sym + i0; uint8_t *restrict Tc = T + 2 * i0;")
open(T, "w", newline="\n").write(t); print("AVX2 / NEON quotient step, BMI2 loops and the sample-based table are in")
