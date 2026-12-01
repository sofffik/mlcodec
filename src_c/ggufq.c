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
