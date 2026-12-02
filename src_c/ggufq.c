/* ggufq: the GGUF repo mode's hot path. For one quantised tensor and a float reference of the same weights:
 *   gq_encode: block codes -> residuals against a prediction made from the block's own law (scales, mins) and the ref
 *   gq_decode: the inverse; the law bytes must already be in place in the output blocks
 *   gq_dequant: block values (used when a Q8_0 file is the reference, and by the tests)
 * The prediction is the same function in both directions and uses only IEEE single operations with no contraction
 * (build with -ffp-contract=off, no fast-math), so a container written on one machine rebuilds on any other.
 * Types use ggml's ids. Layouts follow ggml's block structs. Copyright Sofia Budman. */
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "ggufq_tables.h"

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

enum { T_F32 = 0, T_F16 = 1, T_Q4_0 = 2, T_Q4_1 = 3, T_Q5_0 = 6, T_Q5_1 = 7, T_Q8_0 = 8, T_Q2_K = 10, T_Q3_K = 11,
       T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_IQ4_NL = 20, T_IQ3_S = 21, T_IQ4_XS = 23 };

static const float KV4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static float h2f(const uint8_t *p) {
    uint32_t h = (uint32_t)p[0] | ((uint32_t)p[1] << 8), s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023, f;
    if (e == 0) {
        if (m == 0) f = s << 31;
        else { e = 113; while (!(m & 1024)) { m <<= 1; e--; } m &= 1023; f = (s << 31) | (e << 23) | (m << 13); }
    } else if (e == 31) f = (s << 31) | (255u << 23) | (m << 13);
    else f = (s << 31) | ((e + 112) << 23) | (m << 13);
    float r; memcpy(&r, &f, 4); return r;
}

/* block bytes, weights per block, integer codes per block, code range */
static int tinfo(int t, int *bs, int *wpb, int *nc, int *lo, int *hi) {
    switch (t) {
    case T_Q8_0: *bs = 34; *wpb = 32; *lo = -128; *hi = 127; break;
    case T_Q4_0: *bs = 18; *wpb = 32; *lo = 0; *hi = 15; break;
    case T_Q4_1: *bs = 20; *wpb = 32; *lo = 0; *hi = 15; break;
    case T_Q5_0: *bs = 22; *wpb = 32; *lo = 0; *hi = 31; break;
    case T_Q5_1: *bs = 24; *wpb = 32; *lo = 0; *hi = 31; break;
    case T_IQ4_NL: *bs = 18; *wpb = 32; *lo = 0; *hi = 15; break;
    case T_Q2_K: *bs = 84; *wpb = 256; *lo = 0; *hi = 3; break;
    case T_Q3_K: *bs = 110; *wpb = 256; *lo = 0; *hi = 7; break;
    case T_Q4_K: *bs = 144; *wpb = 256; *lo = 0; *hi = 15; break;
    case T_Q5_K: *bs = 176; *wpb = 256; *lo = 0; *hi = 31; break;
    case T_Q6_K: *bs = 210; *wpb = 256; *lo = 0; *hi = 63; break;
    case T_IQ4_XS: *bs = 136; *wpb = 256; *lo = 0; *hi = 15; break;
    case T_IQ3_S: *bs = 110; *wpb = 256; *lo = 0; *hi = 511; break;
    default: return -1;
    }
    *nc = (t == T_IQ3_S) ? 320 : *wpb;
    return 0;
}

EXPORT int gq_info(int t, int *out4) {            /* block bytes, weights, codes per block */
    int bs, wpb, nc, lo, hi;
    if (tinfo(t, &bs, &wpb, &nc, &lo, &hi)) return -1;
    out4[0] = bs; out4[1] = wpb; out4[2] = nc; out4[3] = hi;
    return 0;
}

/* ---------------------------------------------------------------- codes <-> code bytes */
static void get_codes(int t, const uint8_t *b, int16_t *q) {
    int w, j;
    switch (t) {
    case T_Q8_0: for (w = 0; w < 32; w++) q[w] = (int8_t)b[2 + w]; break;
    case T_Q4_0: case T_IQ4_NL: case T_Q4_1: {
        const uint8_t *qs = b + (t == T_Q4_1 ? 4 : 2);
        for (j = 0; j < 16; j++) { q[j] = qs[j] & 15; q[j + 16] = qs[j] >> 4; }
    } break;
    case T_Q5_0: case T_Q5_1: {
        const uint8_t *h = b + (t == T_Q5_1 ? 4 : 2), *qs = h + 4;
        uint32_t qh = (uint32_t)h[0] | ((uint32_t)h[1] << 8) | ((uint32_t)h[2] << 16) | ((uint32_t)h[3] << 24);
        for (j = 0; j < 16; j++) {
            q[j] = (qs[j] & 15) | (((qh >> j) & 1) << 4);
            q[j + 16] = (qs[j] >> 4) | (((qh >> (j + 16)) & 1) << 4);
        }
    } break;
    case T_Q2_K: case T_Q3_K: {
        const uint8_t *qs = b + (t == T_Q2_K ? 16 : 32), *hm = b;
        for (w = 0; w < 256; w++) {
            int n = w >> 7, jj = (w & 127) >> 5, l = w & 31;
            int v = (qs[n * 32 + l] >> (2 * jj)) & 3;
            if (t == T_Q3_K) v += ((hm[l] >> (4 * n + jj)) & 1) << 2;
            q[w] = (int16_t)v;
        }
    } break;
    case T_Q4_K: case T_Q5_K: {
        const uint8_t *qs = b + (t == T_Q4_K ? 16 : 48), *qh = b + 16;
        for (w = 0; w < 256; w++) {
            int g = w >> 6, l = w & 31, hi = (w >> 5) & 1;
            int v = hi ? (qs[g * 32 + l] >> 4) : (qs[g * 32 + l] & 15);
            if (t == T_Q5_K) v |= ((qh[l] >> (w >> 5)) & 1) << 4;
            q[w] = (int16_t)v;
        }
    } break;
    case T_Q6_K: {
        const uint8_t *ql = b, *qh = b + 128;
        for (w = 0; w < 256; w++) {
            int h = w >> 7, jj = (w & 127) >> 5, i = w & 31;
            int lo = (ql[h * 64 + (jj & 1) * 32 + i] >> (4 * (jj >> 1))) & 15;
            q[w] = (int16_t)(lo | (((qh[h * 32 + i] >> (2 * jj)) & 3) << 4));
        }
    } break;
    case T_IQ4_XS: {
        const uint8_t *qs = b + 8;
        for (int ib = 0; ib < 8; ib++)
            for (j = 0; j < 16; j++) { q[32 * ib + j] = qs[16 * ib + j] & 15; q[32 * ib + 16 + j] = qs[16 * ib + j] >> 4; }
    } break;
    case T_IQ3_S: {
        const uint8_t *qs = b + 2, *qh = b + 66, *sg = b + 74;
        for (w = 0; w < 256; w++) q[w] = (sg[w >> 3] >> (w & 7)) & 1;
        for (int k = 0; k < 64; k++) q[256 + k] = (int16_t)(qs[k] | (((qh[k >> 3] >> (k & 7)) & 1) << 8));
    } break;
    }
}

static void put_codes(int t, const int16_t *q, uint8_t *b) {
    int w, j;
    switch (t) {
    case T_Q8_0: for (w = 0; w < 32; w++) b[2 + w] = (uint8_t)(int8_t)q[w]; break;
    case T_Q4_0: case T_IQ4_NL: case T_Q4_1: {
        uint8_t *qs = b + (t == T_Q4_1 ? 4 : 2);
        for (j = 0; j < 16; j++) qs[j] = (uint8_t)((q[j] & 15) | ((q[j + 16] & 15) << 4));
    } break;
    case T_Q5_0: case T_Q5_1: {
        uint8_t *h = b + (t == T_Q5_1 ? 4 : 2), *qs = h + 4; uint32_t qh = 0;
        for (j = 0; j < 16; j++) {
            qs[j] = (uint8_t)((q[j] & 15) | ((q[j + 16] & 15) << 4));
            qh |= (uint32_t)((q[j] >> 4) & 1) << j; qh |= (uint32_t)((q[j + 16] >> 4) & 1) << (j + 16);
        }
        h[0] = qh & 255; h[1] = (qh >> 8) & 255; h[2] = (qh >> 16) & 255; h[3] = qh >> 24;
    } break;
    case T_Q2_K: case T_Q3_K: {
        uint8_t *qs = b + (t == T_Q2_K ? 16 : 32), *hm = b;
        memset(qs, 0, 64); if (t == T_Q3_K) memset(hm, 0, 32);
        for (w = 0; w < 256; w++) {
            int n = w >> 7, jj = (w & 127) >> 5, l = w & 31;
            qs[n * 32 + l] |= (uint8_t)((q[w] & 3) << (2 * jj));
            if (t == T_Q3_K) hm[l] |= (uint8_t)(((q[w] >> 2) & 1) << (4 * n + jj));
        }
    } break;
    case T_Q4_K: case T_Q5_K: {
        uint8_t *qs = b + (t == T_Q4_K ? 16 : 48), *qh = b + 16;
        memset(qs, 0, 128); if (t == T_Q5_K) memset(qh, 0, 32);
        for (w = 0; w < 256; w++) {
            int g = w >> 6, l = w & 31, hi = (w >> 5) & 1;
            qs[g * 32 + l] |= (uint8_t)((q[w] & 15) << (4 * hi));
            if (t == T_Q5_K) qh[l] |= (uint8_t)(((q[w] >> 4) & 1) << (w >> 5));
        }
    } break;
    case T_Q6_K: {
        uint8_t *ql = b, *qh = b + 128; memset(b, 0, 192);
        for (w = 0; w < 256; w++) {
            int h = w >> 7, jj = (w & 127) >> 5, i = w & 31;
            ql[h * 64 + (jj & 1) * 32 + i] |= (uint8_t)((q[w] & 15) << (4 * (jj >> 1)));
            qh[h * 32 + i] |= (uint8_t)(((q[w] >> 4) & 3) << (2 * jj));
        }
    } break;
    case T_IQ4_XS: {
        uint8_t *qs = b + 8;
        for (int ib = 0; ib < 8; ib++)
            for (j = 0; j < 16; j++) qs[16 * ib + j] = (uint8_t)((q[32 * ib + j] & 15) | ((q[32 * ib + 16 + j] & 15) << 4));
    } break;
    case T_IQ3_S: {
        uint8_t *qs = b + 2, *qh = b + 66, *sg = b + 74;
        memset(qh, 0, 8); memset(sg, 0, 32);
        for (w = 0; w < 256; w++) sg[w >> 3] |= (uint8_t)((q[w] & 1) << (w & 7));
        for (int k = 0; k < 64; k++) { qs[k] = (uint8_t)(q[256 + k] & 255); qh[k >> 3] |= (uint8_t)(((q[256 + k] >> 8) & 1) << (k & 7)); }
    } break;
    }
}

/* ---------------------------------------------------------------- the law: value(w) = a[w] * code(w) + c[w] (affine
 * types), or step[w] * KV4[code] (IQ4), or IQ3_S below */
static void unpack_q3k_scales(const uint8_t *s12, int8_t *sc) {
    uint32_t aux[4], tmp; const uint32_t k1 = 0x03030303u, k2 = 0x0f0f0f0fu;
    memcpy(aux, s12, 12); tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & k2) | (((tmp >> 4) & k1) << 4);
    aux[3] = ((aux[1] >> 4) & k2) | (((tmp >> 6) & k1) << 4);
    aux[0] = (aux[0] & k2) | (((tmp >> 0) & k1) << 4);
    aux[1] = (aux[1] & k2) | (((tmp >> 2) & k1) << 4);
    memcpy(sc, aux, 16);
}

static void scale_min_k4(int j, const uint8_t *q, int *sc, int *m) {
    if (j < 4) { *sc = q[j] & 63; *m = q[j + 4] & 63; }
    else { *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

static void law(int t, const uint8_t *b, float *a, float *c) {
    int w;
    switch (t) {
    case T_Q8_0: { float d = h2f(b); for (w = 0; w < 32; w++) { a[w] = d; c[w] = 0.0f; } } break;
    case T_Q4_0: { float d = h2f(b); for (w = 0; w < 32; w++) { a[w] = d; c[w] = -8.0f * d; } } break;
    case T_Q5_0: { float d = h2f(b); for (w = 0; w < 32; w++) { a[w] = d; c[w] = -16.0f * d; } } break;
    case T_Q4_1: case T_Q5_1: { float d = h2f(b), m = h2f(b + 2); for (w = 0; w < 32; w++) { a[w] = d; c[w] = m; } } break;
    case T_IQ4_NL: { float d = h2f(b); for (w = 0; w < 32; w++) { a[w] = d; c[w] = 0.0f; } } break;
    case T_Q2_K: {
        float d = h2f(b + 80), dm = h2f(b + 82);
        for (w = 0; w < 256; w++) { int s = b[w >> 4]; a[w] = d * (float)(s & 15); c[w] = -(dm * (float)(s >> 4)); }
    } break;
    case T_Q3_K: {
        int8_t sc[16]; float d = h2f(b + 108); unpack_q3k_scales(b + 96, sc);
        for (w = 0; w < 256; w++) { float dl = d * (float)(sc[w >> 4] - 32); a[w] = dl; c[w] = -4.0f * dl; }
    } break;
    case T_Q4_K: case T_Q5_K: {
        float d = h2f(b), dm = h2f(b + 2);
        for (int j = 0; j < 8; j++) {
            int sc, m; scale_min_k4(j, b + 4, &sc, &m);
            float aa = d * (float)sc, cc = -(dm * (float)m);
            for (w = 32 * j; w < 32 * j + 32; w++) { a[w] = aa; c[w] = cc; }
        }
    } break;
    case T_Q6_K: {
        float d = h2f(b + 208);
        for (w = 0; w < 256; w++) { float dl = d * (float)(int8_t)b[192 + (w >> 4)]; a[w] = dl; c[w] = -32.0f * dl; }
    } break;
    case T_IQ4_XS: {
        float d = h2f(b); uint32_t sh = (uint32_t)b[2] | ((uint32_t)b[3] << 8);
        for (int ib = 0; ib < 8; ib++) {
            int ls = ((b[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
            float dl = d * (float)(ls - 32);
            for (w = 32 * ib; w < 32 * ib + 32; w++) { a[w] = dl; c[w] = 0.0f; }
        }
    } break;
    case T_IQ3_S: {                                  /* a = step of the 32-weight sub-block */
        float d = h2f(b);
        for (int s = 0; s < 8; s++) {
            float db = d * (1.0f + 2.0f * (float)((b[106 + s / 2] >> (4 * (s & 1))) & 15));
            for (w = 32 * s; w < 32 * s + 32; w++) { a[w] = db; c[w] = 0.0f; }
        }
    } break;
    }
}

static int16_t LUT3[4096];
static int lut_ready = 0;
static void lut3(void) {                            /* nearest grid row to every point of the 8^4 odd lattice */
    if (lut_ready) return;
    for (int key = 0; key < 4096; key++) {
        int v[4] = {2 * (key & 7) + 1, 2 * ((key >> 3) & 7) + 1, 2 * ((key >> 6) & 7) + 1, 2 * ((key >> 9) & 7) + 1};
        int best = 0, bd = 1 << 30;
        for (int i = 0; i < 512; i++) {
            int dd = 0;
            for (int j = 0; j < 4; j++) { int e = v[j] - GQ_IQ3S_GRID[i][j]; dd += e * e; }
            if (dd < bd) { bd = dd; best = i; }
        }
        LUT3[key] = (int16_t)best;
    }
    lut_ready = 1;
}

EXPORT void gq_init(void) { lut3(); }               /* call once before any threads start */

static int16_t clampi(float x, int lo, int hi) {
    if (!(x == x)) return (int16_t)(lo > 0 ? lo : (hi < 0 ? hi : 0));
    if (x < (float)lo) return (int16_t)lo;
    if (x > (float)hi) return (int16_t)hi;
    return (int16_t)x;
}

static void predict(int t, const uint8_t *b, const float *ref, int16_t *p) {
    float a[256], c[256]; int bs, wpb, nc, lo, hi, w;
    tinfo(t, &bs, &wpb, &nc, &lo, &hi); law(t, b, a, c);
    if (t == T_IQ4_NL || t == T_IQ4_XS) {
        for (w = 0; w < wpb; w++) {
            int best = 0; float be = INFINITY;
            for (int k = 0; k < 16; k++) { float e = fabsf(ref[w] - a[w] * KV4[k]); if (e < be) { be = e; best = k; } }
            p[w] = (int16_t)best;
        }
        return;
    }
    if (t == T_IQ3_S) {
        lut3();
        for (w = 0; w < 256; w++) p[w] = ref[w] < 0.0f;
        for (int k = 0; k < 64; k++) {
            int key = 0;
            for (int j = 0; j < 4; j++) {
                float s = a[4 * k + j], x = (s != 0.0f) ? fabsf(ref[4 * k + j]) / s : 0.0f;
                int L = clampi(rintf((x - 1.0f) * 0.5f), 0, 7);
                key |= L << (3 * j);
            }
            p[256 + k] = LUT3[key];
        }
        return;
    }
    for (w = 0; w < wpb; w++) {
        float x = (a[w] != 0.0f) ? rintf((ref[w] - c[w]) / a[w]) : 0.0f;
        p[w] = clampi(x, lo, hi);
    }
}

EXPORT int64_t gq_encode(int t, const uint8_t *blocks, int64_t nblk, const float *ref, int16_t *res) {
    int bs, wpb, nc, lo, hi; int16_t q[320], p[320];
    if (tinfo(t, &bs, &wpb, &nc, &lo, &hi)) return -1;
    int64_t zeros = 0;
    for (int64_t i = 0; i < nblk; i++) {
        get_codes(t, blocks + i * bs, q); predict(t, blocks + i * bs, ref + i * wpb, p);
        for (int k = 0; k < nc; k++) { int16_t r = (int16_t)(q[k] - p[k]); res[i * nc + k] = r; zeros += (r == 0); }
    }
    return zeros;
}

EXPORT int gq_decode(int t, uint8_t *blocks, int64_t nblk, const float *ref, const int16_t *res) {
    int bs, wpb, nc, lo, hi; int16_t q[320], p[320];
    if (tinfo(t, &bs, &wpb, &nc, &lo, &hi)) return -1;
    for (int64_t i = 0; i < nblk; i++) {
        predict(t, blocks + i * bs, ref + i * wpb, p);
        for (int k = 0; k < nc; k++) q[k] = (int16_t)(p[k] + res[i * nc + k]);
        put_codes(t, q, blocks + i * bs);
    }
    return 0;
}

EXPORT int gq_dequant(int t, const uint8_t *blocks, int64_t nblk, float *out) {
    int bs, wpb, nc, lo, hi; int16_t q[320]; float a[256], c[256];
    if (tinfo(t, &bs, &wpb, &nc, &lo, &hi)) return -1;
    for (int64_t i = 0; i < nblk; i++) {
        const uint8_t *b = blocks + i * bs; float *y = out + i * wpb;
        get_codes(t, b, q); law(t, b, a, c);
        if (t == T_IQ4_NL || t == T_IQ4_XS) for (int w = 0; w < wpb; w++) y[w] = a[w] * KV4[q[w]];
        else if (t == T_IQ3_S)
            for (int w = 0; w < 256; w++) {
                float v = a[w] * (float)GQ_IQ3S_GRID[q[256 + (w >> 2)]][w & 3];
                y[w] = q[w] ? -v : v;
            }
        else for (int w = 0; w < wpb; w++) y[w] = a[w] * (float)q[w] + c[w];
    }
    return 0;
}

/* ---------------------------------------------------------------- the block law, predicted from the reference
 * Until now every quant's law bytes (d, dmin, the 6-bit scales and mins) were stored as they are, and with the codes
 * down to ~0.08 bits the law became ~86 % of what a quant costs. llama.cpp's law is not a min/max of the block (that
 * was measured worse): it is the weighted search of ggml-quants.c. So run that same search on the REFERENCE values and
 * store only the difference. A wrong prediction costs size, never exactness: the same function runs on both sides.
 * Canonical law integers (uint16 each, per block):
 *   Q8_0 / Q4_0 / Q5_0   [d]                              (fp16 bit pattern)
 *   Q4_1 / Q5_1          [d, m]
 *   Q4_K / Q5_K          [d, dmin, 8 scales, 8 mins]      (6-bit integers)
 *   Q6_K                 [d, 16 scales + 128]             (int8 scales)
 *   Q2_K                 [d, dmin, 16 scales, 16 mins]    (4-bit integers)
 *   Q3_K                 [d, 16 scales + 32]              (6-bit integers)
 * Other types return 0 and keep their law bytes as they are. Plain IEEE single operations in a fixed order. */
static int nlaw(int t) {
    switch (t) {
    case T_Q8_0: case T_Q4_0: case T_Q5_0: return 1;
    case T_Q4_1: case T_Q5_1: return 2;
    case T_Q4_K: case T_Q5_K: return 18;
    case T_Q6_K: case T_Q3_K: return 17;
    case T_Q2_K: return 34;
    default: return 0;
    }
}

EXPORT int gq_nlaw(int t) { return nlaw(t); }

/* float32 -> fp16 bits, round to nearest even (ggml's conversion) */
static uint16_t f2h(float f) {
    uint32_t x, sign, mag, e, m, tt, r, half; int sh;
    memcpy(&x, &f, 4); sign = (x & 0x80000000u) >> 16; mag = x & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return (uint16_t)(sign | 0x7E00u);                  /* NaN -> one quiet NaN */
    if (mag >= 0x47800000u) return (uint16_t)(sign | 0x7C00u);                 /* >= 65536 -> inf */
    if ((mag >> 23) < 102) return (uint16_t)sign;                              /* < 2^-25 -> +-0 */
    if (mag < 0x38800000u) {                                                   /* subnormal half */
        sh = 126 - (int)(mag >> 23); m = (mag & 0x007FFFFFu) | 0x00800000u;
        tt = m >> sh; r = m & ((1u << sh) - 1u); half = 1u << (sh - 1);
        if (r > half || (r == half && (tt & 1))) tt++;
        return (uint16_t)(sign | tt);
    }
    e = (mag >> 23) - 112; m = mag & 0x007FFFFFu;
    tt = (e << 10) | (m >> 13); r = m & 0x1FFFu;
    if (r > 0x1000u || (r == 0x1000u && (tt & 1))) tt++;
    return (uint16_t)(sign | tt);
}

static float h2fv(uint16_t h) {                                                /* the half in a canonical law integer */
    uint8_t b[2]; b[0] = (uint8_t)h; b[1] = (uint8_t)(h >> 8); return h2f(b);
}

/* ggml's nearest_int: round half to even through the magic constant */
static int near_int(float fval) {
    float val = fval + 12582912.0f; int32_t i;
    memcpy(&i, &val, 4);
    return (int)((i & 0x007fffff) - 0x00400000);
}

static void put_scale_min_k4(uint8_t *q, const int *ls, const int *lm) {       /* 12 bytes, llama.cpp's packing */
    int j; memset(q, 0, 12);
    for (j = 0; j < 8; j++) {
        int s = ls[j] & 63, m = lm[j] & 63;
        if (j < 4) { q[j] = (uint8_t)s; q[j + 4] = (uint8_t)m; }
        else {
            q[j + 4] = (uint8_t)((s & 0xF) | ((m & 0xF) << 4));
            q[j - 4] |= (uint8_t)((s >> 4) << 6);
            q[j] |= (uint8_t)((m >> 4) << 6);
        }
    }
}

static void put_q3k_scales(uint8_t *q, const int *sc) {                        /* 12 bytes, llama.cpp's packing */
    int j; memset(q, 0, 12);
    for (j = 0; j < 16; j++) {
        int l = sc[j] & 63;
        if (j < 8) q[j] = (uint8_t)(l & 0xF);
        else q[j - 8] |= (uint8_t)((l & 0xF) << 4);
        q[j % 4 + 8] |= (uint8_t)((l >> 4) << (2 * (j / 4)));
    }
}

static void law_get(int t, const uint8_t *b, uint16_t *v) {
    int j;
    switch (t) {
    case T_Q8_0: case T_Q4_0: case T_Q5_0: v[0] = (uint16_t)(b[0] | (b[1] << 8)); break;
    case T_Q4_1: case T_Q5_1: v[0] = (uint16_t)(b[0] | (b[1] << 8)); v[1] = (uint16_t)(b[2] | (b[3] << 8)); break;
    case T_Q4_K: case T_Q5_K:
        v[0] = (uint16_t)(b[0] | (b[1] << 8)); v[1] = (uint16_t)(b[2] | (b[3] << 8));
        for (j = 0; j < 8; j++) { int sc, m; scale_min_k4(j, b + 4, &sc, &m); v[2 + j] = (uint16_t)sc; v[10 + j] = (uint16_t)m; }
        break;
    case T_Q6_K:
        v[0] = (uint16_t)(b[208] | (b[209] << 8));
        for (j = 0; j < 16; j++) v[1 + j] = (uint16_t)((int)(int8_t)b[192 + j] + 128);
        break;
    case T_Q2_K:
        v[0] = (uint16_t)(b[80] | (b[81] << 8)); v[1] = (uint16_t)(b[82] | (b[83] << 8));
        for (j = 0; j < 16; j++) { v[2 + j] = (uint16_t)(b[j] & 15); v[18 + j] = (uint16_t)(b[j] >> 4); }
        break;
    case T_Q3_K: {
        int8_t sc[16]; unpack_q3k_scales(b + 96, sc);
        v[0] = (uint16_t)(b[108] | (b[109] << 8));
        for (j = 0; j < 16; j++) v[1 + j] = (uint16_t)(sc[j] & 63);     /* the stored 6-bit field is the scale + 32 */
    } break;
    default: break;
    }
}

static void law_put(int t, uint8_t *b, const uint16_t *v) {
    int j;
    switch (t) {
    case T_Q8_0: case T_Q4_0: case T_Q5_0: b[0] = (uint8_t)v[0]; b[1] = (uint8_t)(v[0] >> 8); break;
    case T_Q4_1: case T_Q5_1:
        b[0] = (uint8_t)v[0]; b[1] = (uint8_t)(v[0] >> 8); b[2] = (uint8_t)v[1]; b[3] = (uint8_t)(v[1] >> 8); break;
    case T_Q4_K: case T_Q5_K: {
        int ls[8], lm[8];
        b[0] = (uint8_t)v[0]; b[1] = (uint8_t)(v[0] >> 8); b[2] = (uint8_t)v[1]; b[3] = (uint8_t)(v[1] >> 8);
        for (j = 0; j < 8; j++) { ls[j] = v[2 + j] & 63; lm[j] = v[10 + j] & 63; }
        put_scale_min_k4(b + 4, ls, lm);
    } break;
    case T_Q6_K:
        b[208] = (uint8_t)v[0]; b[209] = (uint8_t)(v[0] >> 8);
        for (j = 0; j < 16; j++) b[192 + j] = (uint8_t)((int)v[1 + j] - 128);
        break;
    case T_Q2_K:
        b[80] = (uint8_t)v[0]; b[81] = (uint8_t)(v[0] >> 8); b[82] = (uint8_t)v[1]; b[83] = (uint8_t)(v[1] >> 8);
        for (j = 0; j < 16; j++) b[j] = (uint8_t)((v[2 + j] & 15) | ((v[18 + j] & 15) << 4));
        break;
    case T_Q3_K: {
        int sc[16];
        b[108] = (uint8_t)v[0]; b[109] = (uint8_t)(v[0] >> 8);
        for (j = 0; j < 16; j++) sc[j] = (int)v[1 + j] & 63;
        put_q3k_scales(b + 96, sc);
    } break;
    default: break;
    }
}

/* ggml-quants.c make_qkx2_quants: the scale and min of one sub-block by a weighted search */
static float make_qkx2(int n, int nmax, const float *x, const float *w, float *the_min,
                       float rmin, float rdelta, int nstep, int use_mad) {
    float min = x[0], max = x[0], sum_w = w[0], sum_x = w[0] * x[0], iscale, scale, best_mad = 0.0f;
    int i, is;
    uint8_t L[32], Laux[32];
    for (i = 1; i < n; i++) {
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
        sum_w += w[i]; sum_x += w[i] * x[i];
    }
    if (min > 0.0f) min = 0.0f;
    if (max == min) { *the_min = -min; return 0.0f; }
    iscale = (float)nmax / (max - min); scale = 1.0f / iscale;
    for (i = 0; i < n; i++) {
        int l = near_int(iscale * (x[i] - min));
        float diff;
        l = l < 0 ? 0 : (l > nmax ? nmax : l); L[i] = (uint8_t)l;
        diff = scale * (float)L[i] + min - x[i];
        diff = use_mad ? fabsf(diff) : diff * diff;
        best_mad += w[i] * diff;
    }
    if (nstep < 1) { *the_min = -min; return scale; }
    for (is = 0; is <= nstep; is++) {
        float sum_l = 0.0f, sum_l2 = 0.0f, sum_xl = 0.0f, D;
        iscale = (rmin + rdelta * (float)is + (float)nmax) / (max - min);
        for (i = 0; i < n; i++) {
            int l = near_int(iscale * (x[i] - min));
            l = l < 0 ? 0 : (l > nmax ? nmax : l); Laux[i] = (uint8_t)l;
            sum_l += w[i] * (float)l; sum_l2 += w[i] * (float)l * (float)l; sum_xl += w[i] * (float)l * x[i];
        }
        D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0.0f) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
            float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D, mad = 0.0f;
            if (this_min > 0.0f) { this_min = 0.0f; this_scale = sum_xl / sum_l2; }
            for (i = 0; i < n; i++) {
                float diff = this_scale * (float)Laux[i] + this_min - x[i];
                diff = use_mad ? fabsf(diff) : diff * diff;
                mad += w[i] * diff;
            }
            if (mad < best_mad) {
                for (i = 0; i < n; i++) L[i] = Laux[i];
                best_mad = mad; scale = this_scale; min = this_min;
            }
        }
    }
    *the_min = -min;
    return scale;
}

/* ggml-quants.c make_qx_quants with rmse_type 1 (the weight is x*x); the scale only */
static float make_qx2(int n, int nmax, const float *x, int steps) {
    float max = 0.0f, amax = 0.0f, iscale, sumlx = 0.0f, suml2 = 0.0f, scale, best;
    int i, is;
    for (i = 0; i < n; i++) { float ax = fabsf(x[i]); if (ax > amax) { amax = ax; max = x[i]; } }
    if (amax < 1e-15f) return 0.0f;
    iscale = -(float)nmax / max;
    for (i = 0; i < n; i++) {
        int l = near_int(iscale * x[i]);
        float ww = x[i] * x[i];
        l = l < -nmax ? -nmax : (l > nmax - 1 ? nmax - 1 : l);
        sumlx += ww * x[i] * (float)l; suml2 += ww * (float)l * (float)l;
    }
    scale = suml2 != 0.0f ? sumlx / suml2 : 0.0f;
    best = scale * sumlx;
    for (is = -steps; is <= steps; is++) {
        if (is == 0) continue;
        iscale = -((float)nmax + 0.1f * (float)is) / max;
        sumlx = suml2 = 0.0f;
        for (i = 0; i < n; i++) {
            int l = near_int(iscale * x[i]);
            float ww = x[i] * x[i];
            l = l < -nmax ? -nmax : (l > nmax - 1 ? nmax - 1 : l);
            sumlx += ww * x[i] * (float)l; suml2 += ww * (float)l * (float)l;
        }
        if (suml2 > 0.0f && sumlx * sumlx > best * suml2) { scale = sumlx / suml2; best = scale * sumlx; }
    }
    return scale;
}

static float make_qx(int n, int nmax, const float *x) { return make_qx2(n, nmax, x, 9); }

/* ggml-quants.c make_q3_quants with do_rmse (Q3_K's sub-block scale): a greedy refinement of each code */
static float make_q3(int n, int nmax, const float *x, int tries) {
    float max = 0.0f, amax = 0.0f, iscale, sumlx = 0.0f, suml2 = 0.0f;
    int L[16], i, itry;
    for (i = 0; i < n; i++) { float ax = fabsf(x[i]); if (ax > amax) { amax = ax; max = x[i]; } }
    if (amax < 1e-15f) return 0.0f;
    iscale = -(float)nmax / max;
    for (i = 0; i < n; i++) {
        int l = near_int(iscale * x[i]);
        float ww = x[i] * x[i];
        l = l < -nmax ? -nmax : (l > nmax - 1 ? nmax - 1 : l); L[i] = l;
        sumlx += ww * x[i] * (float)l; suml2 += ww * (float)l * (float)l;
    }
    for (itry = 0; itry < tries; itry++) {
        int changed = 0;
        for (i = 0; i < n; i++) {
            float ww = x[i] * x[i], slx = sumlx - ww * x[i] * (float)L[i], sl2;
            int nl;
            if (!(slx > 0.0f)) continue;
            sl2 = suml2 - ww * (float)L[i] * (float)L[i];
            nl = near_int(x[i] * sl2 / slx);
            nl = nl < -nmax ? -nmax : (nl > nmax - 1 ? nmax - 1 : nl);
            if (nl == L[i]) continue;
            slx += ww * x[i] * (float)nl; sl2 += ww * (float)nl * (float)nl;
            if (sl2 > 0.0f && slx * slx * suml2 > sumlx * sumlx * sl2) {
                L[i] = nl; sumlx = slx; suml2 = sl2; changed++;
            }
        }
        if (!changed) break;
    }
    return suml2 != 0.0f ? sumlx / suml2 : 0.0f;
}

static float make_q3_quants(int n, int nmax, const float *x) { return make_q3(n, nmax, x, 5); }

/* The sub-block scales (and mins) the search finds for `x`, before they are quantised against the block's d. Shared by
 * the plain prediction and the conditional one below. -> how many sub-blocks, 0 for a type without them. */
static int sub_scales(int t, const float *x, float *scales, float *mins) {
    int i, j;
    switch (t) {
    case T_Q4_K: case T_Q5_K: {
        int nmax = (t == T_Q4_K) ? 15 : 31, nstep = (t == T_Q4_K) ? 20 : 15;
        float rmin = (t == T_Q4_K) ? -1.0f : -0.5f, w[32];
        for (j = 0; j < 8; j++) {
            float sum_x2 = 0.0f, av_x;
            for (i = 0; i < 32; i++) sum_x2 += x[32 * j + i] * x[32 * j + i];
            av_x = sqrtf(sum_x2 / 32.0f);
            for (i = 0; i < 32; i++) w[i] = av_x + fabsf(x[32 * j + i]);
            scales[j] = make_qkx2(32, nmax, x + 32 * j, w, &mins[j], rmin, 0.1f, nstep, 0);
        }
        return 8;
    }
    case T_Q2_K: {
        float w[16];
        for (j = 0; j < 16; j++) {
            for (i = 0; i < 16; i++) w[i] = fabsf(x[16 * j + i]);
            scales[j] = make_qkx2(16, 3, x + 16 * j, w, &mins[j], -0.5f, 0.1f, 15, 1);
        }
        return 16;
    }
    case T_Q6_K:
        for (j = 0; j < 16; j++) { scales[j] = make_qx(16, 32, x + 16 * j); mins[j] = 0.0f; }
        return 16;
    case T_Q3_K:
        for (j = 0; j < 16; j++) { scales[j] = make_q3_quants(16, 4, x + 16 * j); mins[j] = 0.0f; }
        return 16;
    default: return 0;
    }
}

/* The scale integers predicted from the reference but quantised against the FILE'S OWN d (and dmin), which v already
 * holds. Measured on real Hub files 2026-12-01: with d predicted too, one bit of difference in d moves every scale of
 * the block, and the law of a Q6_K file then had to be stored as it is (3.09 % of the file) although 99.9 % of the
 * fields were right wherever d happened to match. Conditioned on the stored d there is nothing left to pay. */
static void law_cond_sm(int t, int ns, const float *scales, const float *mins, uint16_t *v) {
    float d, dm;
    int j;
    if (!ns) return;
    d = h2fv(v[0]);
    switch (t) {
    case T_Q4_K: case T_Q5_K: case T_Q2_K: {
        int hi = (t == T_Q2_K) ? 15 : 63, off = (t == T_Q2_K) ? 18 : 10;
        dm = h2fv(v[1]);
        if (!(d > 0.0f) || !(d == d) || !(dm == dm)) return;
        for (j = 0; j < ns; j++) {
            int a = near_int(scales[j] / d);
            v[2 + j] = (uint16_t)(a > hi ? hi : (a < 0 ? 0 : a));
            if (dm > 0.0f) {
                int b2 = near_int(mins[j] / dm);
                v[off + j] = (uint16_t)(b2 > hi ? hi : (b2 < 0 ? 0 : b2));
            } else v[off + j] = 0;
        }
    } break;
    case T_Q6_K: {
        if (!(d != 0.0f) || !(d == d)) return;
        for (j = 0; j < 16; j++) {
            int l = near_int(scales[j] / d);
            v[1 + j] = (uint16_t)((l > 127 ? 127 : (l < -128 ? -128 : l)) + 128);
        }
    } break;
    case T_Q3_K: {
        if (!(d != 0.0f) || !(d == d)) return;
        for (j = 0; j < 16; j++) {
            int l = near_int(scales[j] / d);
            v[1 + j] = (uint16_t)((l < -32 ? -32 : (l > 31 ? 31 : l)) + 32);
        }
    } break;
    default: break;
    }
}

static void law_cond(int t, const float *x, uint16_t *v) {
    float scales[16], mins[16];
    law_cond_sm(t, sub_scales(t, x, scales, mins), scales, mins, v);
}

static void law_pred(int t, const float *x, uint16_t *v) {
    int i, j;
    switch (t) {
    case T_Q8_0: {
        float amax = 0.0f;
        for (i = 0; i < 32; i++) { float a = fabsf(x[i]); if (a > amax) amax = a; }
        v[0] = f2h(amax / 127.0f);
    } break;
    case T_Q4_0: case T_Q5_0: {
        float max = 0.0f, amax = 0.0f;
        for (i = 0; i < 32; i++) { float a = fabsf(x[i]); if (amax < a) { amax = a; max = x[i]; } }
        v[0] = f2h(max / (t == T_Q4_0 ? -8.0f : -16.0f));
    } break;
    case T_Q4_1: case T_Q5_1: {
        float mn = x[0], mx = x[0];
        for (i = 1; i < 32; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
        v[0] = f2h((mx - mn) / (t == T_Q4_1 ? 15.0f : 31.0f)); v[1] = f2h(mn);
    } break;
    case T_Q4_K: case T_Q5_K: {
        int nmax = (t == T_Q4_K) ? 15 : 31, nstep = (t == T_Q4_K) ? 20 : 15;
        float rmin = (t == T_Q4_K) ? -1.0f : -0.5f;
        float scales[8], mins[8], w[32], max_scale = 0.0f, max_min = 0.0f, inv_scale, inv_min;
        int ls[8], lm[8];
        for (j = 0; j < 8; j++) {
            float sum_x2 = 0.0f, av_x;
            for (i = 0; i < 32; i++) sum_x2 += x[32 * j + i] * x[32 * j + i];
            av_x = sqrtf(sum_x2 / 32.0f);
            for (i = 0; i < 32; i++) w[i] = av_x + fabsf(x[32 * j + i]);
            scales[j] = make_qkx2(32, nmax, x + 32 * j, w, &mins[j], rmin, 0.1f, nstep, 0);
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j] > max_min) max_min = mins[j];
        }
        inv_scale = max_scale > 0.0f ? 63.0f / max_scale : 0.0f;
        inv_min = max_min > 0.0f ? 63.0f / max_min : 0.0f;
        for (j = 0; j < 8; j++) {
            int a = near_int(inv_scale * scales[j]), b2 = near_int(inv_min * mins[j]);
            ls[j] = a > 63 ? 63 : (a < 0 ? 0 : a); lm[j] = b2 > 63 ? 63 : (b2 < 0 ? 0 : b2);
        }
        v[0] = f2h(max_scale / 63.0f); v[1] = f2h(max_min / 63.0f);
        for (j = 0; j < 8; j++) { v[2 + j] = (uint16_t)ls[j]; v[10 + j] = (uint16_t)lm[j]; }
    } break;
    case T_Q6_K: {
        float scales[16], max_scale = 0.0f, max_abs = 0.0f, iscale;
        for (j = 0; j < 16; j++) {
            float s = make_qx(16, 32, x + 16 * j), a = fabsf(s);
            scales[j] = s;
            if (a > max_abs) { max_abs = a; max_scale = s; }
        }
        if (max_abs < 1e-15f) { v[0] = 0; for (j = 0; j < 16; j++) v[1 + j] = 128; break; }
        iscale = -128.0f / max_scale;
        v[0] = f2h(1.0f / iscale);
        for (j = 0; j < 16; j++) {
            int l = near_int(iscale * scales[j]);
            if (l > 127) l = 127;
            if (l < -128) l = -128;
            v[1 + j] = (uint16_t)(l + 128);
        }
    } break;
    case T_Q2_K: {
        float scales[16], mins[16], w[16], max_scale = 0.0f, max_min = 0.0f;
        for (j = 0; j < 16; j++) {
            for (i = 0; i < 16; i++) w[i] = fabsf(x[16 * j + i]);
            scales[j] = make_qkx2(16, 3, x + 16 * j, w, &mins[j], -0.5f, 0.1f, 15, 1);
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j] > max_min) max_min = mins[j];
        }
        v[0] = f2h(max_scale > 0.0f ? max_scale / 15.0f : 0.0f);
        v[1] = f2h(max_min > 0.0f ? max_min / 15.0f : 0.0f);
        for (j = 0; j < 16; j++) {
            int a = max_scale > 0.0f ? near_int(15.0f / max_scale * scales[j]) : 0;
            int b2 = max_min > 0.0f ? near_int(15.0f / max_min * mins[j]) : 0;
            v[2 + j] = (uint16_t)(a > 15 ? 15 : (a < 0 ? 0 : a));
            v[18 + j] = (uint16_t)(b2 > 15 ? 15 : (b2 < 0 ? 0 : b2));
        }
    } break;
    case T_Q3_K: {
        float scales[16], max_scale = 0.0f, amax = 0.0f, iscale;
        for (j = 0; j < 16; j++) {
            float s = make_q3_quants(16, 4, x + 16 * j), a = fabsf(s);
            scales[j] = s;
            if (a > amax) { amax = a; max_scale = s; }
        }
        if (max_scale == 0.0f) { v[0] = 0; for (j = 0; j < 16; j++) v[1 + j] = 32; break; }
        iscale = -32.0f / max_scale;
        v[0] = f2h(1.0f / iscale);
        for (j = 0; j < 16; j++) {
            int l = near_int(iscale * scales[j]);
            l = l < -32 ? -32 : (l > 31 ? 31 : l);
            v[1 + j] = (uint16_t)(l + 32);
        }
    } break;
    default: break;
    }
}

/* law_pred with the search results kept: the same statements, the arrays are the caller's */
static void law_pred_sm(int t, const float *x, uint16_t *v, float *sm) {
    float *scales = sm, *mins = sm + 16;
    int i, j;
    for (i = 0; i < 32; i++) sm[i] = 0.0f;
    switch (t) {
    case T_Q8_0: {
        float amax = 0.0f;
        for (i = 0; i < 32; i++) { float a = fabsf(x[i]); if (a > amax) amax = a; }
        v[0] = f2h(amax / 127.0f);
    } break;
    case T_Q4_0: case T_Q5_0: {
        float max = 0.0f, amax = 0.0f;
        for (i = 0; i < 32; i++) { float a = fabsf(x[i]); if (amax < a) { amax = a; max = x[i]; } }
        v[0] = f2h(max / (t == T_Q4_0 ? -8.0f : -16.0f));
    } break;
    case T_Q4_1: case T_Q5_1: {
        float mn = x[0], mx = x[0];
        for (i = 1; i < 32; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
        v[0] = f2h((mx - mn) / (t == T_Q4_1 ? 15.0f : 31.0f)); v[1] = f2h(mn);
    } break;
    case T_Q4_K: case T_Q5_K: {
        int nmax = (t == T_Q4_K) ? 15 : 31, nstep = (t == T_Q4_K) ? 20 : 15;
        float rmin = (t == T_Q4_K) ? -1.0f : -0.5f;
        float w[32], max_scale = 0.0f, max_min = 0.0f, inv_scale, inv_min;
        int ls[8], lm[8];
        for (j = 0; j < 8; j++) {
            float sum_x2 = 0.0f, av_x;
            for (i = 0; i < 32; i++) sum_x2 += x[32 * j + i] * x[32 * j + i];
            av_x = sqrtf(sum_x2 / 32.0f);
            for (i = 0; i < 32; i++) w[i] = av_x + fabsf(x[32 * j + i]);
            scales[j] = make_qkx2(32, nmax, x + 32 * j, w, &mins[j], rmin, 0.1f, nstep, 0);
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j] > max_min) max_min = mins[j];
        }
        inv_scale = max_scale > 0.0f ? 63.0f / max_scale : 0.0f;
        inv_min = max_min > 0.0f ? 63.0f / max_min : 0.0f;
        for (j = 0; j < 8; j++) {
            int a = near_int(inv_scale * scales[j]), b2 = near_int(inv_min * mins[j]);
            ls[j] = a > 63 ? 63 : (a < 0 ? 0 : a); lm[j] = b2 > 63 ? 63 : (b2 < 0 ? 0 : b2);
        }
        v[0] = f2h(max_scale / 63.0f); v[1] = f2h(max_min / 63.0f);
        for (j = 0; j < 8; j++) { v[2 + j] = (uint16_t)ls[j]; v[10 + j] = (uint16_t)lm[j]; }
    } break;
    case T_Q6_K: {
        float max_scale = 0.0f, max_abs = 0.0f, iscale;
        for (j = 0; j < 16; j++) {
            float s = make_qx(16, 32, x + 16 * j), a = fabsf(s);
            scales[j] = s;
            if (a > max_abs) { max_abs = a; max_scale = s; }
        }
        if (max_abs < 1e-15f) { v[0] = 0; for (j = 0; j < 16; j++) v[1 + j] = 128; break; }
        iscale = -128.0f / max_scale;
        v[0] = f2h(1.0f / iscale);
        for (j = 0; j < 16; j++) {
            int l = near_int(iscale * scales[j]);
            if (l > 127) l = 127;
            if (l < -128) l = -128;
            v[1 + j] = (uint16_t)(l + 128);
        }
    } break;
    case T_Q2_K: {
        float w[16], max_scale = 0.0f, max_min = 0.0f;
        for (j = 0; j < 16; j++) {
            for (i = 0; i < 16; i++) w[i] = fabsf(x[16 * j + i]);
            scales[j] = make_qkx2(16, 3, x + 16 * j, w, &mins[j], -0.5f, 0.1f, 15, 1);
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j] > max_min) max_min = mins[j];
        }
        v[0] = f2h(max_scale > 0.0f ? max_scale / 15.0f : 0.0f);
        v[1] = f2h(max_min > 0.0f ? max_min / 15.0f : 0.0f);
        for (j = 0; j < 16; j++) {
            int a = max_scale > 0.0f ? near_int(15.0f / max_scale * scales[j]) : 0;
            int b2 = max_min > 0.0f ? near_int(15.0f / max_min * mins[j]) : 0;
            v[2 + j] = (uint16_t)(a > 15 ? 15 : (a < 0 ? 0 : a));
            v[18 + j] = (uint16_t)(b2 > 15 ? 15 : (b2 < 0 ? 0 : b2));
        }
    } break;
    case T_Q3_K: {
        float max_scale = 0.0f, amax = 0.0f, iscale;
        for (j = 0; j < 16; j++) {
            float s = make_q3_quants(16, 4, x + 16 * j), a = fabsf(s);
            scales[j] = s;
            if (a > amax) { amax = a; max_scale = s; }
        }
        if (max_scale == 0.0f) { v[0] = 0; for (j = 0; j < 16; j++) v[1 + j] = 32; break; }
        iscale = -32.0f / max_scale;
        v[0] = f2h(1.0f / iscale);
        for (j = 0; j < 16; j++) {
            int l = near_int(iscale * scales[j]);
            l = l < -32 ? -32 : (l > 31 ? 31 : l);
            v[1 + j] = (uint16_t)(l + 32);
        }
    } break;
    default: break;
    }
}

/* The same statements with every search cut down to its starting point: one pass a sub-block instead of about
 * forty. What the search then changes is left to the stored difference. */
static void law_cheap_sm(int t, const float *x, uint16_t *v, float *sm) {
    float *scales = sm, *mins = sm + 16;
    int i, j;
    for (i = 0; i < 32; i++) sm[i] = 0.0f;
    switch (t) {
    case T_Q8_0: {
        float amax = 0.0f;
        for (i = 0; i < 32; i++) { float a = fabsf(x[i]); if (a > amax) amax = a; }
        v[0] = f2h(amax / 127.0f);
    } break;
    case T_Q4_0: case T_Q5_0: {
        float max = 0.0f, amax = 0.0f;
        for (i = 0; i < 32; i++) { float a = fabsf(x[i]); if (amax < a) { amax = a; max = x[i]; } }
        v[0] = f2h(max / (t == T_Q4_0 ? -8.0f : -16.0f));
    } break;
    case T_Q4_1: case T_Q5_1: {
        float mn = x[0], mx = x[0];
        for (i = 1; i < 32; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
        v[0] = f2h((mx - mn) / (t == T_Q4_1 ? 15.0f : 31.0f)); v[1] = f2h(mn);
    } break;
    case T_Q4_K: case T_Q5_K: {
        int nmax = (t == T_Q4_K) ? 15 : 31, nstep = (t == T_Q4_K) ? 20 : 15;
        float rmin = (t == T_Q4_K) ? -1.0f : -0.5f;
        float w[32], max_scale = 0.0f, max_min = 0.0f, inv_scale, inv_min;
        int ls[8], lm[8];
        for (j = 0; j < 8; j++) {
            float sum_x2 = 0.0f, av_x;
            for (i = 0; i < 32; i++) sum_x2 += x[32 * j + i] * x[32 * j + i];
            av_x = sqrtf(sum_x2 / 32.0f);
            for (i = 0; i < 32; i++) w[i] = av_x + fabsf(x[32 * j + i]);
            scales[j] = make_qkx2(32, nmax, x + 32 * j, w, &mins[j], rmin, 0.1f, 0, 0);
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j] > max_min) max_min = mins[j];
        }
        inv_scale = max_scale > 0.0f ? 63.0f / max_scale : 0.0f;
        inv_min = max_min > 0.0f ? 63.0f / max_min : 0.0f;
        for (j = 0; j < 8; j++) {
            int a = near_int(inv_scale * scales[j]), b2 = near_int(inv_min * mins[j]);
            ls[j] = a > 63 ? 63 : (a < 0 ? 0 : a); lm[j] = b2 > 63 ? 63 : (b2 < 0 ? 0 : b2);
        }
        v[0] = f2h(max_scale / 63.0f); v[1] = f2h(max_min / 63.0f);
        for (j = 0; j < 8; j++) { v[2 + j] = (uint16_t)ls[j]; v[10 + j] = (uint16_t)lm[j]; }
    } break;
    case T_Q6_K: {
        float max_scale = 0.0f, max_abs = 0.0f, iscale;
        for (j = 0; j < 16; j++) {
            float s = make_qx2(16, 32, x + 16 * j, 0), a = fabsf(s);
            scales[j] = s;
            if (a > max_abs) { max_abs = a; max_scale = s; }
        }
        if (max_abs < 1e-15f) { v[0] = 0; for (j = 0; j < 16; j++) v[1 + j] = 128; break; }
        iscale = -128.0f / max_scale;
        v[0] = f2h(1.0f / iscale);
        for (j = 0; j < 16; j++) {
            int l = near_int(iscale * scales[j]);
            if (l > 127) l = 127;
            if (l < -128) l = -128;
            v[1 + j] = (uint16_t)(l + 128);
        }
    } break;
    case T_Q2_K: {
        float w[16], max_scale = 0.0f, max_min = 0.0f;
        for (j = 0; j < 16; j++) {
            for (i = 0; i < 16; i++) w[i] = fabsf(x[16 * j + i]);
            scales[j] = make_qkx2(16, 3, x + 16 * j, w, &mins[j], -0.5f, 0.1f, 0, 1);
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j] > max_min) max_min = mins[j];
        }
        v[0] = f2h(max_scale > 0.0f ? max_scale / 15.0f : 0.0f);
        v[1] = f2h(max_min > 0.0f ? max_min / 15.0f : 0.0f);
        for (j = 0; j < 16; j++) {
            int a = max_scale > 0.0f ? near_int(15.0f / max_scale * scales[j]) : 0;
            int b2 = max_min > 0.0f ? near_int(15.0f / max_min * mins[j]) : 0;
            v[2 + j] = (uint16_t)(a > 15 ? 15 : (a < 0 ? 0 : a));
            v[18 + j] = (uint16_t)(b2 > 15 ? 15 : (b2 < 0 ? 0 : b2));
        }
    } break;
    case T_Q3_K: {
        float max_scale = 0.0f, amax = 0.0f, iscale;
        for (j = 0; j < 16; j++) {
            float s = make_q3(16, 4, x + 16 * j, 0), a = fabsf(s);
            scales[j] = s;
            if (a > amax) { amax = a; max_scale = s; }
        }
        if (max_scale == 0.0f) { v[0] = 0; for (j = 0; j < 16; j++) v[1 + j] = 32; break; }
        iscale = -32.0f / max_scale;
        v[0] = f2h(1.0f / iscale);
        for (j = 0; j < 16; j++) {
            int l = near_int(iscale * scales[j]);
            l = l < -32 ? -32 : (l > 31 ? 31 : l);
            v[1 + j] = (uint16_t)(l + 32);
        }
    } break;
    default: break;
    }
}

EXPORT int gq_lawget(int t, const uint8_t *blocks, int64_t nblk, uint16_t *out) {
    int bs, wpb, nc, lo, hi, nl = nlaw(t); int64_t i;
    if (!nl || tinfo(t, &bs, &wpb, &nc, &lo, &hi)) return -1;
    for (i = 0; i < nblk; i++) law_get(t, blocks + i * bs, out + i * nl);
    return 0;
}

EXPORT int gq_lawput(int t, uint8_t *blocks, int64_t nblk, const uint16_t *in) {
    int bs, wpb, nc, lo, hi, nl = nlaw(t); int64_t i;
    if (!nl || tinfo(t, &bs, &wpb, &nc, &lo, &hi)) return -1;
    for (i = 0; i < nblk; i++) law_put(t, blocks + i * bs, in + i * nl);
    return 0;
}

EXPORT int gq_lawpred(int t, const float *ref, int64_t nblk, uint16_t *out) {
    int bs, wpb, nc, lo, hi, nl = nlaw(t); int64_t i;
    if (!nl || tinfo(t, &bs, &wpb, &nc, &lo, &hi)) return -1;
    for (i = 0; i < nblk; i++) law_pred(t, ref + i * wpb, out + i * nl);
    return 0;
}

/* The same as gq_lawpred, and also the sub-block scales and mins the search found: sm holds 32 floats a block
 * (16 scales, 16 mins). gq_lawcond2 then needs no second search. law_pred_sm is law_pred statement for statement,
 * with the two arrays owned by the caller, so the law is the same bit for bit (checked in tests/test_ggufq_c.py). */
EXPORT int gq_lawpred2(int t, const float *ref, int64_t nblk, uint16_t *out, float *sm) {
    int bs, wpb, nc, lo, hi, nl = nlaw(t); int64_t i;
    if (!nl || tinfo(t, &bs, &wpb, &nc, &lo, &hi)) return -1;
    for (i = 0; i < nblk; i++) law_pred_sm(t, ref + i * wpb, out + i * nl, sm + i * 32);
    return 0;
}

/* the cheap prediction: the law from the starting point of every search, and those starting scales / mins in sm */
EXPORT int gq_lawcheap2(int t, const float *ref, int64_t nblk, uint16_t *out, float *sm) {
    int bs, wpb, nc, lo, hi, nl = nlaw(t); int64_t i;
    if (!nl || tinfo(t, &bs, &wpb, &nc, &lo, &hi)) return -1;
    for (i = 0; i < nblk; i++) law_cheap_sm(t, ref + i * wpb, out + i * nl, sm + i * 32);
    return 0;
}

/* in/out as gq_lawcond, from the stored search results instead of the reference values */
EXPORT int gq_lawcond2(int t, const float *sm, int64_t nblk, uint16_t *v) {
    int bs, wpb, nc, lo, hi, nl = nlaw(t), ns; int64_t i;
    if (!nl || tinfo(t, &bs, &wpb, &nc, &lo, &hi)) return -1;
    ns = (t == T_Q4_K || t == T_Q5_K) ? 8 : (t == T_Q2_K || t == T_Q6_K || t == T_Q3_K) ? 16 : 0;
    for (i = 0; i < nblk; i++) law_cond_sm(t, ns, sm + i * 32, sm + i * 32 + 16, v + i * nl);
    return 0;
}

/* in/out: every block's d (and dmin) must already be the file's own; the scale integers are filled in */
EXPORT int gq_lawcond(int t, const float *ref, int64_t nblk, uint16_t *v) {
    int bs, wpb, nc, lo, hi, nl = nlaw(t); int64_t i;
    if (!nl || tinfo(t, &bs, &wpb, &nc, &lo, &hi)) return -1;
    for (i = 0; i < nblk; i++) law_cond(t, ref + i * wpb, v + i * nl);
    return 0;
}

EXPORT int gq_nhead(int t) {                      /* how many law integers come before the scales (d, dmin) */
    switch (t) {
    case T_Q4_K: case T_Q5_K: case T_Q2_K: return 2;
    case T_Q6_K: case T_Q3_K: return 1;
    default: return nlaw(t);
    }
}

/* signed 16-bit residuals -> folded 16-bit (r << 1) ^ (r >> 15); st: zeros, values of size one, the largest folded value */
EXPORT int gq_zig(const int16_t *src, size_t n, uint16_t *dst, uint64_t *st)
{
    uint64_t z0 = 0, z1 = 0; unsigned mx = 0;
    for (size_t i = 0; i < n; i++) {
        int r = src[i]; unsigned z = (((unsigned)r << 1) ^ (unsigned)(r >> 31)) & 0xFFFFu;
        dst[i] = (uint16_t)z; z0 += z == 0; z1 += (z - 1u) < 2u; if (z > mx) mx = z;
    }
    st[0] = z0; st[1] = z1; st[2] = mx; return 0;
}

/* folded residuals (8- or 16-bit) -> signed 16-bit: (z >> 1) ^ -(z & 1) */
EXPORT int gq_unzig(const void *src, int wide, size_t n, int16_t *dst)
{
    if (wide) { const uint16_t *s = (const uint16_t *)src; for (size_t i = 0; i < n; i++) { unsigned z = s[i]; dst[i] = (int16_t)((z >> 1) ^ (0u - (z & 1))); } }
    else { const uint8_t *s = (const uint8_t *)src; for (size_t i = 0; i < n; i++) { unsigned z = s[i]; dst[i] = (int16_t)((z >> 1) ^ (0u - (z & 1))); } }
    return 0;
}
