/*
 * ulp.c - OUR REIMPLEMENTATION of ULPack, written from the text of the paper only:
 *   A. S. Ashok, "ULPack: Reference-Conditioned Lossless Compression of Checkpoint Trajectories",
 *   arXiv:2610.14184 (v1 9 Oct 2026, v2 27 Nov 2026).  The authors' code is not public.
 * It is not ULPack's byte format: the paper names the fields of a blob but not their layout. NOTES.md lists what the
 * paper specifies, what it leaves open and what was chosen here.
 *
 * Model (paper, Section 3 and Appendices A, B):
 *   key      phi(u) = u ^ signbit for a clear sign bit, ~u for a set sign bit           (order-preserving key)
 *   d        (phi(target) - phi(reference)) mod 2^w                                     (modular displacement)
 *   shift    per reference-exponent context: the number of low zero bits shared by every d of the context;
 *            they are shifted out (v2, "Shared trailing zeros")
 *   z        zigzag of the shifted signed displacement: 0, -1, 1, -2, ... -> 0, 1, 2, 3, ...
 *   b        bit length of z (0..w), coded with a table per exponent field e of the REFERENCE value
 *   q1       the bit below the leading one, for b >= 2, table per (e, b)
 *   q2       the next bit, for b >= 3, table per (e, b, q1)
 *   raw tail the lowest max(0, b - 3) bits of z, written verbatim, in element order
 *   Tables are counted per tensor, normalised, and sent for occupied contexts only; the three symbol streams are
 *   three separate sections, each coded with static-table interleaved rANS.
 *
 * Chosen here (the paper gives no value): 12-bit frequencies, 31-bit rANS state with 16-bit words, 8 lanes
 * (symbol j of a section belongs to lane j mod 8, one shared word stream per section), layout below.
 *
 * Blob (all fields little endian):
 *   0   "ULPK"
 *   4   version (1)
 *   5   format: 0 bfloat16, 1 float16, 2 float32
 *   6   flags: 1 = a shift section follows the header, 2 = no exponent context (the paper's ablation)
 *   7   number of lanes (8)
 *   8   u64 element count
 *   16  u64 bytes of section 1 (lengths), 24 u64 bytes of section 2 (q1), 32 u64 bytes of section 3 (q2)
 *   40  u64 number of raw-tail bits
 *   48  [flag 1: u16 m, then m x (u16 exponent context, u8 shift), contexts ascending, shifts 1..w-1]
 *   section 1: u16 K, K x (u16 e, (w+1) x u16 frequency, sum 4096), min(8, n) x u32 lane states, u16 words
 *   section 2: u16 K, K x (u16 e*(w+1)+b, u16 frequency of bit 0),  min(8, n2) x u32 lane states, u16 words
 *   section 3: u16 K, K x (u16 (e*(w+1)+b)*2+q1, u16 frequency of bit 0), min(8, n3) x u32 lane states, u16 words
 *   raw tail: bits packed from the least significant bit of each byte upwards
 *
 * Whole-number arithmetic only, one thread. Build: cc -O3 -shared -fPIC -o libulp.so ulp.c  (ulp.py does it).
 */
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define ULP_API __declspec(dllexport)
#elif defined(__GNUC__)
#define ULP_API __attribute__((visibility("default")))
#else
#define ULP_API
#endif
#if defined(__GNUC__)
#define ULP_INLINE static inline __attribute__((always_inline))
#else
#define ULP_INLINE static inline
#endif

/* formats and encoder options of ulp_encode_ex */
#define ULP_BF16 0
#define ULP_F16 1
#define ULP_F32 2
#define ULP_NO_SHIFT 1          /* do not shift out shared trailing zeros (the paper's v1 coder, "no shift" row of Table 10) */
#define ULP_NO_EXP 2            /* one context instead of the reference exponent (the paper's ablation, Table 13) */

#ifndef ULP_SCALE
#define ULP_SCALE 12            /* bits of a normalised frequency; other values only for sensitivity tests */
#endif
#if ULP_SCALE < 10 || ULP_SCALE > 14
#error "ULP_SCALE must be 10..14"
#endif
#define TOT (1u << ULP_SCALE)
#define RL (1u << 15)           /* rANS state lives in [2^15, 2^31) */
#define NL 8                    /* lanes */
#define HDR 48
#define VERSION (ULP_SCALE == 12 ? 1 : (0x80 | ULP_SCALE))
#define NEMAX 256
#define NBMAX 33
#define BLK 2048
#define F_SHIFT 1
#define F_NOEXP 2

/* ---------------------------------------------------------------- small helpers ---------------------------------------------------------------- */
static inline unsigned bitlen32(uint32_t z)
{
#if defined(__GNUC__)
    return z ? 32u - (unsigned)__builtin_clz(z) : 0u;
#else
    unsigned b = 0; while (z) { b++; z >>= 1; } return b;
#endif
}
static inline unsigned ctz32(uint32_t z)                       /* z != 0 */
{
#if defined(__GNUC__)
    return (unsigned)__builtin_ctz(z);
#else
    unsigned b = 0; while (!(z & 1)) { b++; z >>= 1; } return b;
#endif
}
static inline uint32_t rd16le(const uint8_t *p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8); }
static inline uint32_t rd32le(const uint8_t *p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24); }
static inline uint64_t rd64le(const uint8_t *p) { return (uint64_t)rd32le(p) | ((uint64_t)rd32le(p + 4) << 32); }
static inline void wr16le(uint8_t *p, uint32_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
static inline void wr32le(uint8_t *p, uint32_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24); }
static inline void wr64le(uint8_t *p, uint64_t v) { wr32le(p, (uint32_t)v); wr32le(p + 4, (uint32_t)(v >> 32)); }

typedef struct { int W, esh, ne; uint32_t emask; } Cfg;
static int cfg_init(Cfg *c, int fmt, int noexp)
{
    switch (fmt) {
    case ULP_BF16: c->W = 16; c->esh = 7; c->emask = 0xFF; break;      /* 1 sign, 8 exponent, 7 fraction bits */
    case ULP_F16: c->W = 16; c->esh = 10; c->emask = 0x1F; break;      /* 1 sign, 5 exponent, 10 fraction bits */
    case ULP_F32: c->W = 32; c->esh = 23; c->emask = 0xFF; break;      /* 1 sign, 8 exponent, 23 fraction bits */
    default: return 1;
    }
    c->ne = (int)c->emask + 1;
    if (noexp) { c->emask = 0; c->ne = 1; }
    return 0;
}

#define WMASK(W) ((W) == 32 ? 0xFFFFFFFFu : 0xFFFFu)
ULP_INLINE uint32_t rdv(const void *p, size_t i, const int W)
{
    if (W == 16) { uint16_t v; memcpy(&v, (const uint8_t *)p + 2 * i, 2); return v; }
    else { uint32_t v; memcpy(&v, (const uint8_t *)p + 4 * i, 4); return v; }
}
ULP_INLINE void wrv(void *p, size_t i, uint32_t x, const int W)
{
    if (W == 16) { uint16_t v = (uint16_t)x; memcpy((uint8_t *)p + 2 * i, &v, 2); }
    else memcpy((uint8_t *)p + 4 * i, &x, 4);
}
/* order-preserving key and its inverse (Appendix A): sign clear -> u ^ h, sign set -> ~u */
ULP_INLINE uint32_t key(uint32_t u, const int W) { const uint32_t h = 1u << (W - 1); return u ^ (h | ((0u - (u >> (W - 1))) & (h - 1))); }
ULP_INLINE uint32_t unkey(uint32_t k, const int W) { const uint32_t h = 1u << (W - 1); return k ^ (h | ((0u - (1u ^ (k >> (W - 1)))) & (h - 1))); }
/* zigzag of a w-bit two's-complement displacement and its inverse: 0, -1, 1, -2 -> 0, 1, 2, 3 */
ULP_INLINE uint32_t zig(uint32_t d, const int W) { return ((d << 1) ^ (0u - (d >> (W - 1)))) & WMASK(W); }
ULP_INLINE uint32_t unzig(uint32_t z, const int W) { return ((z >> 1) ^ (0u - (z & 1))) & WMASK(W); }

/* counts -> frequencies with sum TOT, every counted symbol at least 1: nearest whole number, then the difference
 * goes to (or comes from) the largest frequency; ties to the lowest symbol. The total of h must not be 0. */
static void normalise(const uint64_t *h, int ns, uint16_t *f)
{
    uint64_t tot = 0; long sum = 0; int s, best;
    for (s = 0; s < ns; s++) tot += h[s];
    for (s = 0; s < ns; s++) {
        f[s] = 0;
        if (h[s]) { uint64_t v = (h[s] * TOT + tot / 2) / tot; if (v < 1) v = 1; f[s] = (uint16_t)v; sum += (long)v; }
    }
    while (sum != (long)TOT) {
        best = -1;
        for (s = 0; s < ns; s++) if (f[s] > (sum > (long)TOT ? 1 : 0) && (best < 0 || f[s] > f[best])) best = s;
        if (sum > (long)TOT) { long d = sum - (long)TOT; if (d > (long)f[best] - 1) d = (long)f[best] - 1; f[best] = (uint16_t)(f[best] - d); sum -= d; }
        else { f[best] = (uint16_t)(f[best] + ((long)TOT - sum)); sum = (long)TOT; }
    }
}

/* ---------------------------------------------------------------- rANS ---------------------------------------------------------------- */
/* Encoder symbol: the division by the frequency is a multiplication by a reciprocal (exact for states below 2^31). */
typedef struct { uint32_t xmax, rcp, bias; uint16_t cmpl, shift; } Enc;
static void enc_init(Enc *e, uint32_t fr, uint32_t cum)
{
    e->xmax = ((RL >> ULP_SCALE) << 16) * fr; e->cmpl = (uint16_t)(TOT - fr);
    if (fr < 2) { e->rcp = ~0u; e->shift = 0; e->bias = cum + TOT - 1; }
    else { uint32_t sh = 0; while (fr > (1u << sh)) sh++; e->rcp = (uint32_t)(((1ull << (sh + 31)) + fr - 1) / fr); e->shift = (uint16_t)(sh - 1); e->bias = cum; }
}
/* one symbol; the words of a section are written from its end towards its start. Needs 2 writable bytes below *p. */
ULP_INLINE uint32_t put(uint32_t v, uint8_t **p, const Enc *e)
{
    uint32_t m = v >= e->xmax, q;
    (*p)[-2] = (uint8_t)v; (*p)[-1] = (uint8_t)(v >> 8); *p -= 2 * m; v >>= (m << 4);
    q = (uint32_t)(((uint64_t)v * e->rcp) >> 32) >> e->shift;
    return v + e->bias + q * e->cmpl;
}

typedef struct {
    uint64_t H[NEMAX * NBMAX * 4];                             /* joint counts of (e, b, q1 q2) */
    Enc e1[NEMAX * NBMAX], e2[NEMAX * NBMAX * 2], e3[NEMAX * NBMAX * 4];
    uint16_t f1[NEMAX * NBMAX], f2[NEMAX * NBMAX], f3[NEMAX * NBMAX * 2];
    uint32_t orv[NEMAX]; uint8_t sh[NEMAX], occ[NEMAX];
} EncWS;

/* Algorithm 2, lines 2-6: residual, exponent, bit length of every element; counts for the three tables.
 * sym[i] = b | (q1 << 7) | (q2 << 6); orv[e] collects the set bits of every displacement of context e. */
ULP_INLINE void hist_pass(const int W, const Cfg *c, const void *T, const void *R, size_t n, EncWS *ws, uint8_t *sym)
{
    const uint32_t NB = (uint32_t)W + 1, emask = c->emask; const int esh = c->esh; size_t i;
    for (i = 0; i < n; i++) {
        const uint32_t r = rdv(R, i, W), x = rdv(T, i, W), e = (r >> esh) & emask;
        const uint32_t d = (key(x, W) - key(r, W)) & WMASK(W), z = zig(d, W) >> ws->sh[e];
        const uint32_t b = bitlen32(z), t = (uint32_t)((((uint64_t)z << 3) >> b) & 3);
        ws->orv[e] |= d; sym[i] = (uint8_t)(b | (t << 6)); ws->H[((size_t)e * NB + b) * 4 + t]++;
    }
}

/* q1 (sel 1) or q2 (sel 0) of the elements with b >= bmin, in reverse; m = their number. Returns 1 if out of room. */
ULP_INLINE int enc_bin(const int W, const Cfg *c, const void *R, const uint8_t *sym, size_t n, size_t m, unsigned bmin, int sel,
                       const Enc *tab, uint32_t *st, const uint8_t *lo, uint8_t **pp)
{
    const uint32_t NB = (uint32_t)W + 1, emask = c->emask; const int esh = c->esh;
    uint32_t buf[BLK]; size_t i1 = n, j = m; uint8_t *p = *pp;
    while (i1 > 0) {
        const size_t i0 = ((i1 - 1) / BLK) * BLK; size_t i, k = 0;
        for (i = i0; i < i1; i++) {
            const uint32_t v = sym[i], b = v & 63, e = (rdv(R, i, W) >> esh) & emask;
            buf[k] = (((e * NB + b) << 2) | (v >> 6)) >> sel; k += b >= bmin;
        }
        while (k && (j & 7)) { if (p - lo < 2) return 1; j--; k--; st[j & 7] = put(st[j & 7], &p, &tab[buf[k]]); }
        while (k >= 8) {
            if (p - lo < 16) return 1;
            k -= 8; j -= 8;
            st[7] = put(st[7], &p, &tab[buf[k + 7]]); st[6] = put(st[6], &p, &tab[buf[k + 6]]);
            st[5] = put(st[5], &p, &tab[buf[k + 5]]); st[4] = put(st[4], &p, &tab[buf[k + 4]]);
            st[3] = put(st[3], &p, &tab[buf[k + 3]]); st[2] = put(st[2], &p, &tab[buf[k + 2]]);
            st[1] = put(st[1], &p, &tab[buf[k + 1]]); st[0] = put(st[0], &p, &tab[buf[k]]);
        }
        while (k) { if (p - lo < 2) return 1; j--; k--; st[j & 7] = put(st[j & 7], &p, &tab[buf[k]]); }
        i1 = i0;
    }
    *pp = p; return 0;
}

ULP_INLINE size_t enc_impl(const int W, const Cfg *c, int fmt, int flags, const void *T, const void *R, size_t n, uint8_t *out, size_t cap)
{
    const uint32_t NB = (uint32_t)W + 1, NE = (uint32_t)c->ne, emask = c->emask; const int esh = c->esh;
    EncWS *ws = (EncWS *)malloc(sizeof(EncWS)); uint8_t *sym = (uint8_t *)malloc(n ? n : 1), *q, *p; const uint8_t *lo;
    uint64_t n2 = 0, n3 = 0, tailbits = 0; size_t K1 = 0, K2 = 0, K3 = 0, nsh = 0, pos, fixed, tb, s1, s2, s3, nl, i, ret = 0;
    uint32_t e, b, st[NL]; int l;

    if (!ws || !sym || cap < HDR) goto done;
    memset(ws->H, 0, (size_t)NE * NB * 4 * sizeof(uint64_t)); memset(ws->orv, 0, sizeof ws->orv); memset(ws->sh, 0, sizeof ws->sh);
    hist_pass(W, c, T, R, n, ws, sym);
    if (!(flags & ULP_NO_SHIFT)) {                              /* shared trailing zeros of a context (Appendix B, v2) */
        for (e = 0; e < NE; e++) if (ws->orv[e] && ctz32(ws->orv[e])) { ws->sh[e] = (uint8_t)ctz32(ws->orv[e]); nsh++; }
        if (nsh) { memset(ws->H, 0, (size_t)NE * NB * 4 * sizeof(uint64_t)); hist_pass(W, c, T, R, n, ws, sym); }
    }

    /* Algorithm 2, line 7: tables of the occupied contexts */
    memset(ws->f2, 0xFF, sizeof ws->f2); memset(ws->f3, 0xFF, sizeof ws->f3);
    for (e = 0; e < NE; e++) {
        uint64_t row[NBMAX], rt = 0; uint32_t cum = 0;
        for (b = 0; b < NB; b++) { const uint64_t *h = &ws->H[((size_t)e * NB + b) * 4]; row[b] = h[0] + h[1] + h[2] + h[3]; rt += row[b]; }
        ws->occ[e] = rt != 0;
        if (!rt) continue;
        K1++; normalise(row, (int)NB, &ws->f1[e * NB]);
        for (b = 0; b < NB; b++) { const uint32_t f = ws->f1[e * NB + b]; if (f) enc_init(&ws->e1[e * NB + b], f, cum); cum += f; }
        for (b = 2; b < NB; b++) if (row[b]) {
            const uint64_t *h = &ws->H[((size_t)e * NB + b) * 4]; const uint32_t cx = e * NB + b; uint64_t h2[2]; uint16_t f[2]; int q1;
            h2[0] = h[0] + h[1]; h2[1] = h[2] + h[3];
            K2++; n2 += row[b]; normalise(h2, 2, f); ws->f2[cx] = f[0];
            if (f[0]) enc_init(&ws->e2[cx * 2], f[0], 0);
            if (f[1]) enc_init(&ws->e2[cx * 2 + 1], f[1], f[0]);
            if (b < 3) continue;
            n3 += row[b]; tailbits += row[b] * (b - 3);
            for (q1 = 0; q1 < 2; q1++) if (h2[q1]) {
                K3++; normalise(h + q1 * 2, 2, f); ws->f3[cx * 2 + q1] = f[0];
                if (f[0]) enc_init(&ws->e3[(cx * 2 + q1) * 2], f[0], 0);
                if (f[1]) enc_init(&ws->e3[(cx * 2 + q1) * 2 + 1], f[1], f[0]);
            }
        }
    }
    tb = (size_t)((tailbits + 7) / 8);
    fixed = HDR + (nsh ? 2 + 3 * nsh : 0) + (2 + K1 * (2 + 2 * NB)) + (2 + K2 * 4) + (2 + K3 * 4) + 4 * 3 * NL;
    if (cap < fixed + 64 || cap - fixed - 64 < tb) goto done;

    pos = HDR;
    if (nsh) {
        q = out + pos; wr16le(q, (uint32_t)nsh); q += 2;
        for (e = 0; e < NE; e++) if (ws->sh[e]) { wr16le(q, e); q[2] = ws->sh[e]; q += 3; }
        pos = (size_t)(q - out);
    }

    /* section 1 (Algorithm 2, line 8): the length b of every element under context e */
    q = out + pos; wr16le(q, (uint32_t)K1); q += 2;
    for (e = 0; e < NE; e++) if (ws->occ[e]) { wr16le(q, e); q += 2; for (b = 0; b < NB; b++) { wr16le(q, ws->f1[e * NB + b]); q += 2; } }
    nl = n < NL ? n : NL; lo = q + 4 * nl;
    for (l = 0; l < NL; l++) st[l] = RL;
    p = out + cap; i = n;
    while (i & 7) {
        if (p - lo < 2) goto done;
        i--; st[i & 7] = put(st[i & 7], &p, &ws->e1[((rdv(R, i, W) >> esh) & emask) * NB + (sym[i] & 63)]);
    }
#define S1(l) st[l] = put(st[l], &p, &ws->e1[((rdv(R, i + (l), W) >> esh) & emask) * NB + (sym[i + (l)] & 63)])
    while (i) {
        if (p - lo < 16) goto done;
        i -= 8; S1(7); S1(6); S1(5); S1(4); S1(3); S1(2); S1(1); S1(0);
    }
#undef S1
    for (l = 0; l < (int)nl; l++) wr32le(q + 4 * l, st[l]);
    s1 = (size_t)(out + cap - p); memmove(q + 4 * nl, p, s1); s1 += (size_t)(q + 4 * nl - (out + pos)); pos += s1;

    /* section 2 (line 9): q1 under (e, b) for b >= 2 */
    q = out + pos; wr16le(q, (uint32_t)K2); q += 2;
    for (i = 0; i < (size_t)NE * NB; i++) if (ws->f2[i] != 0xFFFF) { wr16le(q, (uint32_t)i); wr16le(q + 2, ws->f2[i]); q += 4; }
    nl = n2 < NL ? (size_t)n2 : NL; lo = q + 4 * nl; p = out + cap;
    for (l = 0; l < NL; l++) st[l] = RL;
    if (enc_bin(W, c, R, sym, n, (size_t)n2, 2, 1, ws->e2, st, lo, &p)) goto done;
    for (l = 0; l < (int)nl; l++) wr32le(q + 4 * l, st[l]);
    s2 = (size_t)(out + cap - p); memmove(q + 4 * nl, p, s2); s2 += (size_t)(q + 4 * nl - (out + pos)); pos += s2;

    /* section 3 (line 10): q2 under (e, b, q1) for b >= 3 */
    q = out + pos; wr16le(q, (uint32_t)K3); q += 2;
    for (i = 0; i < (size_t)NE * NB * 2; i++) if (ws->f3[i] != 0xFFFF) { wr16le(q, (uint32_t)i); wr16le(q + 2, ws->f3[i]); q += 4; }
    nl = n3 < NL ? (size_t)n3 : NL; lo = q + 4 * nl; p = out + cap;
    for (l = 0; l < NL; l++) st[l] = RL;
    if (enc_bin(W, c, R, sym, n, (size_t)n3, 3, 0, ws->e3, st, lo, &p)) goto done;
    for (l = 0; l < (int)nl; l++) wr32le(q + 4 * l, st[l]);
    s3 = (size_t)(out + cap - p); memmove(q + 4 * nl, p, s3); s3 += (size_t)(q + 4 * nl - (out + pos)); pos += s3;

    /* raw tail (line 11): the lowest max(0, b - 3) bits of every z, in element order */
    if (cap - pos < tb + 8) goto done;
    {
        uint64_t acc = 0; unsigned cnt = 0;
        q = out + pos;
        for (i = 0; i < n; i++) {
            const uint32_t bl = sym[i] & 63, nb = bl > 3 ? bl - 3 : 0, r = rdv(R, i, W), x = rdv(T, i, W);
            const uint32_t z = zig((key(x, W) - key(r, W)) & WMASK(W), W) >> ws->sh[(r >> esh) & emask];
            acc |= (uint64_t)(z & ((1u << nb) - 1)) << cnt; cnt += nb;
            wr64le(q, acc); q += cnt >> 3; acc >>= (cnt & ~7u); cnt &= 7;
        }
        if (cnt) q++;
        if ((size_t)(q - (out + pos)) != tb) goto done;
    }
    memcpy(out, "ULPK", 4); out[4] = (uint8_t)VERSION; out[5] = (uint8_t)fmt;
    out[6] = (uint8_t)((nsh ? F_SHIFT : 0) | ((flags & ULP_NO_EXP) ? F_NOEXP : 0)); out[7] = NL;
    wr64le(out + 8, (uint64_t)n); wr64le(out + 16, (uint64_t)s1); wr64le(out + 24, (uint64_t)s2); wr64le(out + 32, (uint64_t)s3); wr64le(out + 40, tailbits);
    ret = pos + tb;
done:
    free(ws); free(sym); return ret;
}

/* ---------------------------------------------------------------- decoder ---------------------------------------------------------------- */
typedef struct {
    uint32_t fc[(NEMAX + 1) * NBMAX];                          /* frequency | start << 16 of (table row, b) */
    uint16_t rowof[NEMAX], tab2[NEMAX * NBMAX], tab3[NEMAX * NBMAX * 2];   /* tab2, tab3: frequency of bit 0; 0xFFFF = no such context */
    uint8_t sh[NEMAX];
} DecWS;

/* a word is read only if the state asks for one; FAST needs 2 readable bytes at p even when none is consumed */
#define RENORM_FAST(v, p) { const uint32_t lt_ = (v) < RL, w_ = rd16le(p); (v) = ((v) << (lt_ << 4)) | (w_ & (0u - lt_)); (p) += 2 * lt_; }
#define RENORM_SAFE(v, p, end) { if ((v) < RL) { if ((end) - (p) < 2) return 1; (v) = ((v) << 16) | rd16le(p); (p) += 2; } }

/* q1 (third 0, stored in bit 7 of bb) or q2 (third 1, bit 6) of the elements with b >= bmin. Returns 1 on a damaged stream. */
ULP_INLINE int dec_bin(const int W, const Cfg *c, const void *R, uint8_t *bb, size_t n, unsigned bmin, int third, const uint16_t *tab,
                       uint32_t *st, const uint8_t **pp, const uint8_t *end)
{
    const uint32_t NB = (uint32_t)W + 1, emask = c->emask; const int esh = c->esh, osh = third ? 6 : 7;
    size_t idx[BLK + 8], i0, k = 0, t, g; uint32_t cx[BLK + 8], bad = 0; const uint8_t *p = *pp;
#define BSTEP(v, t, RENORM) { const uint32_t f0_ = tab[cx[t]], m_ = (v) & (TOT - 1), bit_ = m_ >= f0_; bad |= f0_; \
        (v) = (bit_ ? TOT - f0_ : f0_) * ((v) >> ULP_SCALE) + m_ - (bit_ ? f0_ : 0); RENORM; bb[idx[t]] |= (uint8_t)(bit_ << osh); }
    for (i0 = 0; i0 < n; i0 += BLK) {
        const size_t i1 = n - i0 < BLK ? n : i0 + BLK; size_t i;
        for (i = i0; i < i1; i++) {
            const uint32_t v = bb[i], b = v & 63, e = (rdv(R, i, W) >> esh) & emask;
            idx[k] = i; cx[k] = third ? (e * NB + b) * 2 + (v >> 7) : e * NB + b; k += b >= bmin;
        }
        g = k & ~(size_t)7; t = 0;
        if (g) {
            uint32_t v0 = st[0], v1 = st[1], v2 = st[2], v3 = st[3], v4 = st[4], v5 = st[5], v6 = st[6], v7 = st[7];
            for (; t < g && end - p >= 16; t += 8) {
                BSTEP(v0, t, RENORM_FAST(v0, p)) BSTEP(v1, t + 1, RENORM_FAST(v1, p)) BSTEP(v2, t + 2, RENORM_FAST(v2, p)) BSTEP(v3, t + 3, RENORM_FAST(v3, p))
                BSTEP(v4, t + 4, RENORM_FAST(v4, p)) BSTEP(v5, t + 5, RENORM_FAST(v5, p)) BSTEP(v6, t + 6, RENORM_FAST(v6, p)) BSTEP(v7, t + 7, RENORM_FAST(v7, p))
            }
            st[0] = v0; st[1] = v1; st[2] = v2; st[3] = v3; st[4] = v4; st[5] = v5; st[6] = v6; st[7] = v7;
            for (; t < g; t++) BSTEP(st[t & 7], t, RENORM_SAFE(st[t & 7], p, end))
        }
        for (t = g; t < k; t++) { idx[t - g] = idx[t]; cx[t - g] = cx[t]; }
        k -= g;
    }
    for (t = 0; t < k; t++) BSTEP(st[t], t, RENORM_SAFE(st[t], p, end))
#undef BSTEP
    *pp = p; return (bad & 0x8000) != 0;
}

/* reads the lane states of a section; returns 1 if one is outside [2^15, 2^31) */
static int get_states(const uint8_t *q, size_t nl, uint32_t *st)
{
    size_t l;
    for (l = 0; l < NL; l++) st[l] = RL;
    for (l = 0; l < nl; l++) { st[l] = rd32le(q + 4 * l); if (st[l] < RL || st[l] >= (RL << 16)) return 1; }
    return 0;
}
static int states_done(const uint32_t *st) { int l; for (l = 0; l < NL; l++) if (st[l] != RL) return 0; return 1; }

ULP_INLINE int dec_stage1(const int W, const Cfg *c, const DecWS *ws, const uint8_t *slots, const void *R, uint8_t *bb, size_t n,
                          uint32_t *st, const uint8_t **pp, const uint8_t *end)
{
    const uint32_t NB = (uint32_t)W + 1, emask = c->emask; const int esh = c->esh; uint32_t bad = 0; const uint8_t *p = *pp; size_t i = 0;
#define LSTEP(v, i, RENORM) { const uint32_t ent_ = ws->rowof[(rdv(R, i, W) >> esh) & emask], row_ = ent_ & 0x7FFF, m_ = (v) & (TOT - 1); \
        const uint32_t s_ = slots[(size_t)row_ * TOT + m_], fc_ = ws->fc[row_ * NB + s_]; bad |= ent_; \
        (v) = (fc_ & 0xFFFF) * ((v) >> ULP_SCALE) + m_ - (fc_ >> 16); RENORM; bb[i] = (uint8_t)s_; }
    if (n >= 8) {
        uint32_t v0 = st[0], v1 = st[1], v2 = st[2], v3 = st[3], v4 = st[4], v5 = st[5], v6 = st[6], v7 = st[7];
        for (; n - i >= 8 && end - p >= 16; i += 8) {
            LSTEP(v0, i, RENORM_FAST(v0, p)) LSTEP(v1, i + 1, RENORM_FAST(v1, p)) LSTEP(v2, i + 2, RENORM_FAST(v2, p)) LSTEP(v3, i + 3, RENORM_FAST(v3, p))
            LSTEP(v4, i + 4, RENORM_FAST(v4, p)) LSTEP(v5, i + 5, RENORM_FAST(v5, p)) LSTEP(v6, i + 6, RENORM_FAST(v6, p)) LSTEP(v7, i + 7, RENORM_FAST(v7, p))
        }
        st[0] = v0; st[1] = v1; st[2] = v2; st[3] = v3; st[4] = v4; st[5] = v5; st[6] = v6; st[7] = v7;
    }
    for (; i < n; i++) LSTEP(st[i & 7], i, RENORM_SAFE(st[i & 7], p, end))
#undef LSTEP
    *pp = p; return (bad & 0x8000) != 0;
}

/* in[HDR + shift section ..] = the three sections and the tail; sizes already checked against len by the caller */
ULP_INLINE int dec_impl(const int W, const Cfg *c, DecWS *ws, const uint8_t *in, size_t s1, size_t s2, size_t s3, uint64_t tailbits,
                        const void *R, void *out, size_t n)
{
    const uint32_t NB = (uint32_t)W + 1, NE = (uint32_t)c->ne, emask = c->emask; const int esh = c->esh;
    const size_t tb = (size_t)((tailbits + 7) / 8);
    uint8_t *bb = (uint8_t *)malloc(n ? n : 1), *slots = NULL; const uint8_t *p, *end;
    uint64_t cnt[64], n2 = 0, n3 = 0, tbits = 0; uint32_t st[NL], K, k, b; size_t nl, i, tbytes; long prev; int ret = 1;

    if (!bb) goto done;
    /* section 1 */
    if (s1 < 2) goto done;
    K = rd16le(in); tbytes = 2 + (size_t)K * (2 + 2 * NB); nl = n < NL ? n : NL;
    if (K > NE || s1 < tbytes + 4 * nl || ((s1 - tbytes - 4 * nl) & 1)) goto done;
    slots = (uint8_t *)malloc(((size_t)K + 1) * TOT);
    if (!slots) goto done;
    for (k = 0; k < NE; k++) ws->rowof[k] = (uint16_t)(K | 0x8000);
    for (k = 0, p = in + 2, prev = -1; k < K; k++) {
        const uint32_t e = rd16le(p); uint32_t cum = 0;
        if ((long)e <= prev || e >= NE) goto done;
        prev = (long)e; ws->rowof[e] = (uint16_t)k; p += 2;
        for (b = 0; b < NB; b++, p += 2) {
            const uint32_t f = rd16le(p);
            if (f > TOT - cum) goto done;
            ws->fc[k * NB + b] = f | (cum << 16); memset(slots + (size_t)k * TOT + cum, (int)b, f); cum += f;
        }
        if (cum != TOT) goto done;
    }
    memset(slots + (size_t)K * TOT, 0, TOT); memset(&ws->fc[K * NB], 0, NB * sizeof(uint32_t)); ws->fc[K * NB] = TOT;   /* row of a context without a table */
    if (get_states(p, nl, st)) goto done;
    p += 4 * nl; end = in + s1;
    if (dec_stage1(W, c, ws, slots, R, bb, n, st, &p, end) || p != end || !states_done(st)) goto done;

    memset(cnt, 0, sizeof cnt);
    for (i = 0; i < n; i++) cnt[bb[i]]++;
    for (b = 2; b < NB; b++) { n2 += cnt[b]; if (b >= 3) { n3 += cnt[b]; tbits += cnt[b] * (b - 3); } }
    if (tbits != tailbits) goto done;

    /* section 2 */
    in += s1;
    if (s2 < 2) goto done;
    K = rd16le(in); tbytes = 2 + (size_t)K * 4; nl = n2 < NL ? (size_t)n2 : NL;
    if (K > NE * NB || s2 < tbytes + 4 * nl || ((s2 - tbytes - 4 * nl) & 1)) goto done;
    memset(ws->tab2, 0xFF, sizeof ws->tab2);
    for (k = 0, p = in + 2, prev = -1; k < K; k++, p += 4) {
        const uint32_t cx = rd16le(p), f0 = rd16le(p + 2);
        if ((long)cx <= prev || cx >= NE * NB || cx % NB < 2 || f0 > TOT) goto done;
        prev = (long)cx; ws->tab2[cx] = (uint16_t)f0;
    }
    if (get_states(p, nl, st)) goto done;
    p += 4 * nl; end = in + s2;
    if (dec_bin(W, c, R, bb, n, 2, 0, ws->tab2, st, &p, end) || p != end || !states_done(st)) goto done;

    /* section 3 */
    in += s2;
    if (s3 < 2) goto done;
    K = rd16le(in); tbytes = 2 + (size_t)K * 4; nl = n3 < NL ? (size_t)n3 : NL;
    if (K > NE * NB * 2 || s3 < tbytes + 4 * nl || ((s3 - tbytes - 4 * nl) & 1)) goto done;
    memset(ws->tab3, 0xFF, sizeof ws->tab3);
    for (k = 0, p = in + 2, prev = -1; k < K; k++, p += 4) {
        const uint32_t cx = rd16le(p), f0 = rd16le(p + 2);
        if ((long)cx <= prev || cx >= NE * NB * 2 || (cx >> 1) % NB < 3 || f0 > TOT) goto done;
        prev = (long)cx; ws->tab3[cx] = (uint16_t)f0;
    }
    if (get_states(p, nl, st)) goto done;
    p += 4 * nl; end = in + s3;
    if (dec_bin(W, c, R, bb, n, 3, 1, ws->tab3, st, &p, end) || p != end || !states_done(st)) goto done;

    /* raw tail, implicit leading one, inverse residual transform (Algorithm 1, DecodeResidual) */
    in += s3;
    {
        uint64_t bp = 0; uint32_t bad = 0;
        for (i = 0; i < n; i++) {
            const uint32_t r = rdv(R, i, W), s = ws->sh[(r >> esh) & emask], v = bb[i], bl = v & 63, nb = bl > 3 ? bl - 3 : 0;
            const size_t by = (size_t)(bp >> 3); uint64_t w; uint32_t z;
            if (tb - by >= 8) w = rd64le(in + by);
            else { unsigned j; for (w = 0, j = 0; by + j < tb; j++) w |= (uint64_t)in[by + j] << (8 * j); }
            z = (uint32_t)(((uint64_t)(4 | (v >> 6)) << bl) >> 3) | ((uint32_t)(w >> (bp & 7)) & ((1u << nb) - 1));
            bp += nb; bad |= bl + s > (uint32_t)W;
            z = ((z << s) | ((0u - (z & 1)) & ((1u << s) - 1))) & WMASK(W);
            wrv(out, i, unkey((key(r, W) + unzig(z, W)) & WMASK(W), W), W);
        }
        if (bad) goto done;
    }
    ret = 0;
done:
    free(bb); free(slots); return ret;
}

/* ---------------------------------------------------------------- exported ---------------------------------------------------------------- */
static size_t enc16(const Cfg *c, int fmt, int flags, const void *T, const void *R, size_t n, uint8_t *out, size_t cap) { return enc_impl(16, c, fmt, flags, T, R, n, out, cap); }
static size_t enc32(const Cfg *c, int fmt, int flags, const void *T, const void *R, size_t n, uint8_t *out, size_t cap) { return enc_impl(32, c, fmt, flags, T, R, n, out, cap); }
static int dec16(const Cfg *c, DecWS *ws, const uint8_t *in, size_t s1, size_t s2, size_t s3, uint64_t tailbits, const void *R, void *out, size_t n) { return dec_impl(16, c, ws, in, s1, s2, s3, tailbits, R, out, n); }
static int dec32(const Cfg *c, DecWS *ws, const uint8_t *in, size_t s1, size_t s2, size_t s3, uint64_t tailbits, const void *R, void *out, size_t n) { return dec_impl(32, c, ws, in, s1, s2, s3, tailbits, R, out, n); }

/* An output buffer of this size is always enough for n values of W bits (16 or 32). 0 for another W.
 * Tables and lane states, plus at most W + 8 bits per value: W - 3 raw bits, under 5.8 bits for the length (33 symbols,
 * frequencies at least 2/3 of the counted share), under 1.8 bits for each of q1 and q2. */
ULP_API size_t ulp_bound(int W, size_t n)
{
    const size_t nb = (size_t)W + 1, k1 = n < 256 ? n : 256, k2 = n < 256 * nb ? n : 256 * nb, k3 = n < 512 * nb ? n : 512 * nb;
    if (W != 16 && W != 32) return 0;
    return HDR + (2 + 3 * k1) + (2 + k1 * (2 + 2 * nb)) + (2 + 4 * k2) + (2 + 4 * k3) + 12 * NL + n * (size_t)(W / 8 + 1) + 128;
}

/* fmt: ULP_BF16, ULP_F16 or ULP_F32 (it selects the exponent field used as context); flags: 0, ULP_NO_SHIFT, ULP_NO_EXP.
 * target, ref: n bit patterns of 16 or 32 bits in the byte order of the machine. Returns the bytes written, 0 on failure
 * (bad argument, no memory, or cap too small; cap = ulp_bound() is always enough). */
ULP_API size_t ulp_encode_ex(int fmt, int flags, const void *target, const void *ref, size_t n, void *out, size_t cap)
{
    Cfg c;
    if ((flags & ~(ULP_NO_SHIFT | ULP_NO_EXP)) || cfg_init(&c, fmt, flags & ULP_NO_EXP) || !out || (n && (!target || !ref))) return 0;
    if (n > ((size_t)-1) / 8) return 0;
    return c.W == 16 ? enc16(&c, fmt, flags, target, ref, n, (uint8_t *)out, cap) : enc32(&c, fmt, flags, target, ref, n, (uint8_t *)out, cap);
}

/* W = 32: float32. W = 16: BFLOAT16 (8 exponent bits). IEEE float16 has a 5-bit exponent field: use ulp_encode_ex(ULP_F16, ...). */
ULP_API size_t ulp_encode(int W, const void *target, const void *ref, size_t n, void *out, size_t cap)
{
    if (W != 16 && W != 32) return 0;
    return ulp_encode_ex(W == 16 ? ULP_BF16 : ULP_F32, 0, target, ref, n, out, cap);
}

/* 0 = ok. The format (bfloat16 / float16 / float32) and the options are read from the blob; its width must be W and its
 * element count n. On a non-zero return the contents of out are undefined (but nothing outside out[0 .. n) is written). */
ULP_API int ulp_decode(int W, const void *in_, size_t len, const void *ref, void *out, size_t n)
{
    const uint8_t *in = (const uint8_t *)in_, *q; Cfg c; DecWS *ws; uint64_t s1, s2, s3, tailbits, tb; size_t rest; int flags, ret;
    if (!in || len < HDR || memcmp(in, "ULPK", 4) || in[4] != VERSION || in[7] != NL || (n && (!ref || !out))) return 1;
    flags = in[6];
    if ((flags & ~(F_SHIFT | F_NOEXP)) || cfg_init(&c, in[5], flags & F_NOEXP) || c.W != W || rd64le(in + 8) != (uint64_t)n) return 1;
    s1 = rd64le(in + 16); s2 = rd64le(in + 24); s3 = rd64le(in + 32); tailbits = rd64le(in + 40); rest = len - HDR;
    if (n > ((size_t)-1) / 8 || tailbits > (uint64_t)n * (uint64_t)(W - 3)) return 1;
    tb = (tailbits + 7) / 8;
    if (s1 > rest) return 1;
    rest -= (size_t)s1;
    if (s2 > rest) return 1;
    rest -= (size_t)s2;
    if (s3 > rest) return 1;
    rest -= (size_t)s3;
    if (tb > rest) return 1;
    rest -= (size_t)tb;                                         /* what is left is the shift section */
    ws = (DecWS *)malloc(sizeof(DecWS));
    if (!ws) return 1;
    memset(ws->sh, 0, sizeof ws->sh); q = in + HDR; ret = 1;
    if (flags & F_SHIFT) {
        uint32_t m, k; long prev = -1;
        if (rest < 2) goto done;
        m = rd16le(q);
        if (m < 1 || m > (uint32_t)c.ne || rest != 2 + 3 * (size_t)m) goto done;
        for (k = 0, q += 2; k < m; k++, q += 3) {
            const uint32_t e = rd16le(q), s = q[2];
            if ((long)e <= prev || e >= (uint32_t)c.ne || s < 1 || s > (uint32_t)W - 1) goto done;
            prev = (long)e; ws->sh[e] = (uint8_t)s;
        }
    } else if (rest) goto done;
    ret = W == 16 ? dec16(&c, ws, q, (size_t)s1, (size_t)s2, (size_t)s3, tailbits, ref, out, n)
                  : dec32(&c, ws, q, (size_t)s1, (size_t)s2, (size_t)s3, tailbits, ref, out, n);
done:
    free(ws); return ret;
}

/* Sizes inside a blob, for reports: st[0] header + shift section, st[1..3] the three coded sections (tables, states,
 * words), st[4] raw tail, st[5] tables only, st[6] element count, st[7] flags. 0 = ok. */
ULP_API int ulp_stats(const void *in_, size_t len, uint64_t *st)
{
    const uint8_t *in = (const uint8_t *)in_; Cfg c; uint64_t s[3], tb, tab = 0; size_t rest, pos; int k;
    if (!in || !st || len < HDR || memcmp(in, "ULPK", 4) || in[4] != VERSION || cfg_init(&c, in[5], in[6] & F_NOEXP)) return 1;
    s[0] = rd64le(in + 16); s[1] = rd64le(in + 24); s[2] = rd64le(in + 32); tb = (rd64le(in + 40) + 7) / 8; rest = len - HDR;
    for (k = 0; k < 3; k++) { if (s[k] > rest) return 1; rest -= (size_t)s[k]; }
    if (tb > rest) return 1;
    rest -= (size_t)tb; pos = HDR + rest;
    for (k = 0; k < 3; k++) {
        if (s[k] < 2) return 1;
        tab += 2 + (uint64_t)rd16le(in + pos) * (k ? 4 : 2 + 2 * ((uint64_t)c.W + 1)); pos += (size_t)s[k];
    }
    st[0] = HDR + rest; st[1] = s[0]; st[2] = s[1]; st[3] = s[2]; st[4] = tb; st[5] = tab; st[6] = rd64le(in + 8); st[7] = in[6];
    return 0;
}
