/* ggufq: the GGUF repo mode's hot path. For one quantised tensor and a float reference of the same weights:
 *   gq_encode: block codes -> residuals against a prediction made from the block's own law (scales, mins) and the ref
 *   gq_decode: the inverse; the law bytes must already be in place in the output blocks
 *   gq_dequant: block values (used when a Q8_0 file is the reference, and by the tests)
 * The prediction is the same function in both directions and uses only IEEE single operations with no contraction
 * (build with -ffp-contract=off, no fast-math), so a container written on one machine rebuilds on any other.
 * Types use ggml's ids. Layouts follow ggml's block structs. Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md). */
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include "ggufq_tables.h"

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

enum { T_F32 = 0, T_F16 = 1, T_Q4_0 = 2, T_Q4_1 = 3, T_Q5_0 = 6, T_Q5_1 = 7, T_Q8_0 = 8, T_Q2_K = 10, T_Q3_K = 11,
       T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_IQ4_NL = 20, T_IQ3_S = 21, T_IQ4_XS = 23,
       T_IQ2_XXS = 16, T_IQ2_XS = 17, T_IQ3_XXS = 18, T_IQ2_S = 22, T_IQ1_S = 19, T_IQ1_M = 29,
       T_IQ3_S_R = 121 };                             /* IQ3_S coded the codebook way (below); not a GGUF type id */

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
    case T_IQ2_XXS: *bs = 66; *wpb = 256; *lo = 0; *hi = 32 + 255; *nc = 224 + 32; return 0;     /* codebook types: */
    case T_IQ2_XS: *bs = 74; *wpb = 256; *lo = 0; *hi = 32 + 511; *nc = 224 + 32; return 0;      /* sign codes, then */
    case T_IQ2_S: *bs = 82; *wpb = 256; *lo = 0; *hi = 32 + 1023; *nc = 256 + 32; return 0;      /* one rank code a group */
    case T_IQ3_XXS: *bs = 98; *wpb = 256; *lo = 0; *hi = 16 + 255; *nc = 224 + 64; return 0;
    case T_IQ3_S_R: *bs = 110; *wpb = 256; *lo = 0; *hi = 16 + 511; *nc = 256 + 64; return 0;
    case T_IQ1_S: *bs = 50; *wpb = 256; *lo = 0; *hi = 64 + 2047; *nc = 8 + 32; return 0;       /* shift codes, then rank codes */
    case T_IQ1_M: *bs = 56; *wpb = 256; *lo = 0; *hi = 64 + 2047; *nc = 32 + 32; return 0;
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
    case T_IQ2_XXS: case T_IQ3_XXS: {                /* a = step of the 32-weight sub-block; its 4 bits sit above the signs */
        float d = h2f(b), f = (t == T_IQ2_XXS) ? 0.25f : 0.5f;
        for (int s = 0; s < 8; s++) {
            float db = d * (0.5f + (float)((t == T_IQ2_XXS ? b[2 + 8 * s + 7] : b[66 + 4 * s + 3]) >> 4)) * f;
            for (w = 32 * s; w < 32 * s + 32; w++) { a[w] = db; c[w] = 0.0f; }
        }
    } break;
    case T_IQ2_XS: case T_IQ2_S: {                   /* a = step of the 16-weight sub-block */
        float d = h2f(b); const uint8_t *sc = b + (t == T_IQ2_XS ? 66 : 74);
        for (int s = 0; s < 16; s++) {
            float db = d * (0.5f + (float)((sc[s / 2] >> (4 * (s & 1))) & 15)) * 0.25f;
            for (w = 16 * s; w < 16 * s + 16; w++) { a[w] = db; c[w] = 0.0f; }
        }
    } break;
    case T_IQ1_S: {                                  /* a = step of the 32-weight sub-block: d * (2 * 3-bit multiplier + 1) */
        float d = h2f(b);
        for (int s = 0; s < 8; s++) {
            float dl = d * (float)(2 * ((b[35 + 2 * s] >> 4) & 7) + 1);
            for (w = 32 * s; w < 32 * s + 32; w++) { a[w] = dl; c[w] = 0.0f; }
        }
    } break;
    case T_IQ1_M: {                                  /* 16-weight sub-blocks; the fp16 d is the top nibbles of the four scale words */
        uint8_t db[2] = {(uint8_t)((b[49] >> 4) | (b[51] & 0xF0)), (uint8_t)((b[53] >> 4) | (b[55] & 0xF0))}; float d = h2f(db);
        for (int s = 0; s < 16; s++) {
            unsigned u = (unsigned)b[48 + 2 * (s / 4)] | ((unsigned)b[49 + 2 * (s / 4)] << 8);
            float dl = d * (float)(2 * ((u >> (3 * (s % 4))) & 7) + 1);
            for (w = 16 * s; w < 16 * s + 16; w++) { a[w] = dl; c[w] = 0.0f; }
        }
    } break;
    case T_IQ3_S: case T_IQ3_S_R: {                  /* a = step of the 32-weight sub-block */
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

/* ---------------------------------------------------------------- codebook types: IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS
 * (and IQ3_S once more, as id T_IQ3_S_R, for new containers). A block is: one fp16 scale, a 4-bit multiplier for each
 * sub-block, a sign for every weight (in three of the types 7 stored signs for 8 weights: the 8th makes the number of
 * negatives even), and for each group of 4 or 8 weights the index of a row of a fixed codebook of magnitudes.
 * Codes of a block, in this order:
 *   sign codes   stored sign XOR predicted sign. Predicted: the sign of the reference; where the parity rule holds
 *                and the reference has an odd number of negatives in the 8, the weight of smallest magnitude is
 *                flipped (what ggml's quantiser does, without its importance weights).
 *   rank codes   one for each group. With the block's own step and the STORED signs, the group of the reference
 *                becomes a point y, kept in fixed point (1/16 or 1/64 of a codebook unit, |y| < 8192 units); it is rounded to the
 *                lattice of the codebook's levels, and a table gives the K codebook rows nearest to that lattice
 *                point. The code is the rank of the stored row among those K by squared distance to y (ties: table
 *                order), or K + row when it is not among them. Distances are integers (four table lookups a row),
 *                so the order of operations cannot change a rank.
 * Measured on real files (unsloth/Qwen3.5-0.8B-GGUF, research/codec_free/PREDICTION_iqprobe.md): the stored row is
 * the nearest for 82-92 % of the groups and among the 4 nearest for 98.7-99.9 %, so a rank costs 0.5-1.0 bit where
 * the index field costs 8-10. Any block bytes are rebuilt exactly: the codes are a bijection given the reference. */
typedef struct { int t, gw, ng, nlev, par, K; const unsigned char *grid; float lev[8]; int16_t *lut; uint8_t *sub; int mid[8], lfp[8], fp; } cbk;
static cbk CB[] = {
    {T_IQ2_XXS, 8, 256, 3, 1, 32, &GQ_IQ2XXS_GRID[0][0], {8, 25, 43}, 0},
    {T_IQ2_XS, 8, 512, 3, 1, 32, &GQ_IQ2XS_GRID[0][0], {8, 25, 43}, 0},
    {T_IQ2_S, 8, 1024, 3, 0, 32, &GQ_IQ2S_GRID[0][0], {8, 25, 43}, 0},
    {T_IQ3_XXS, 4, 256, 8, 1, 16, &GQ_IQ3XXS_GRID[0][0], {4, 12, 20, 28, 36, 44, 52, 62}, 0},
    {T_IQ3_S_R, 4, 512, 8, 0, 16, &GQ_IQ3S_GRID[0][0], {1, 3, 5, 7, 9, 11, 13, 15}, 0},
    {T_IQ1_S, 8, 2048, 3, 2, 64, &GQ_IQ1S_GRID[0][0], {0, 1, 2}, 0},      /* par 2 / 3: signed rows, a shift a sub-block / a group */
    {T_IQ1_M, 8, 2048, 3, 3, 64, &GQ_IQ1S_GRID[0][0], {0, 1, 2}, 0},
};
static cbk *cb_of(int t) {
    for (size_t i = 0; i < sizeof CB / sizeof CB[0]; i++) if (CB[i].t == t) return &CB[i];
    return 0;
}

/* lattice point (one level a weight) -> its K nearest codebook rows, nearest first, ties by row number. Integers. */
static int cb_prepare(cbk *k) {
    if (k->lut) return 0;
    int nk = 1, K = k->K, gw = k->gw;
    for (int j = 0; j < gw; j++) nk *= k->nlev;
    k->fp = (k->lev[k->nlev - 1] < 16.0f) ? 64 : 16;                 /* fixed-point units a codebook unit: the top level stays under 1024 */
    int16_t *lut = (int16_t *)malloc((size_t)nk * (size_t)K * sizeof(int16_t));
    uint8_t *sub = (uint8_t *)malloc((size_t)k->ng * 4);            /* a row as four table keys: a level, or a pair of levels */
    if (!lut || !sub) { free(lut); free(sub); return -1; }
    for (int l = 0; l < k->nlev; l++) { k->lfp[l] = k->fp * (int)k->lev[l]; if (l + 1 < k->nlev) k->mid[l] = (k->fp / 2) * ((int)k->lev[l] + (int)k->lev[l + 1]); }
    for (int i = 0; i < k->ng; i++) {
        int li[8];
        for (int j = 0; j < gw; j++) {
            li[j] = -1;
            for (int l = 0; l < k->nlev; l++) if ((int)k->lev[l] == (int)k->grid[(size_t)i * gw + j]) li[j] = l;
            if (li[j] < 0) { free(lut); free(sub); return -1; }      /* a codebook value that is not one of the levels */
        }
        for (int q = 0; q < 4; q++) sub[4 * i + q] = (uint8_t)(gw == 4 ? li[q] : li[2 * q] + k->nlev * li[2 * q + 1]);
    }
    for (int key = 0; key < nk; key++) {
        int v[8], bd[64], m = 0, x = key; int16_t *bi = lut + (size_t)key * K;
        for (int j = 0; j < gw; j++) { v[j] = (int)k->lev[x % k->nlev]; x /= k->nlev; }
        for (int i = 0; i < k->ng; i++) {
            const unsigned char *g = k->grid + (size_t)i * gw; int dd = 0, p;
            for (int j = 0; j < gw; j++) { int e = v[j] - (int)g[j]; dd += e * e; }
            if (m == K) { if (dd >= bd[K - 1]) continue; p = K - 1; } else p = m++;
            while (p > 0 && bd[p - 1] > dd) { bd[p] = bd[p - 1]; bi[p] = bi[p - 1]; p--; }
            bd[p] = dd; bi[p] = (int16_t)i;
        }
    }
    k->sub = sub; k->lut = lut;
    return 0;
}

EXPORT int gq_cb_prepare(int t) {                    /* call once for a codebook type before any threads use it */
    cbk *k = cb_of(t);
    return k ? cb_prepare(k) : 0;
}

static uint32_t rd32(const uint8_t *p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24); }
static void wr32(uint8_t *p, uint32_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24); }
static void sign7(unsigned si, uint8_t *neg) {       /* 7 stored signs -> 8: the last one makes the count even */
    unsigned par = 0;
    for (int j = 0; j < 7; j++) { neg[j] = (uint8_t)((si >> j) & 1); par ^= (si >> j) & 1; }
    neg[7] = (uint8_t)par;
}
static unsigned pack7(const uint8_t *neg) { unsigned si = 0; for (int j = 0; j < 7; j++) si |= (unsigned)(neg[j] & 1) << j; return si; }

/* the stored sign of each of the 256 weights (1 = negative) and the codebook row of each group */
static void cb_get(const cbk *k, const uint8_t *b, uint8_t *neg, int *idx) {
    int g, w, j;
    switch (k->t) {
    case T_IQ2_XXS: case T_IQ3_XXS:
        for (int s = 0; s < 8; s++) {
            uint32_t aux = rd32(k->t == T_IQ2_XXS ? b + 2 + 8 * s + 4 : b + 66 + 4 * s);
            for (int q = 0; q < 4; q++) sign7((aux >> (7 * q)) & 127, neg + 8 * (4 * s + q));
            if (k->t == T_IQ2_XXS) for (int q = 0; q < 4; q++) idx[4 * s + q] = b[2 + 8 * s + q];
        }
        if (k->t == T_IQ3_XXS) for (g = 0; g < 64; g++) idx[g] = b[2 + g];
        break;
    case T_IQ2_XS:
        for (g = 0; g < 32; g++) {
            unsigned v = (unsigned)b[2 + 2 * g] | ((unsigned)b[3 + 2 * g] << 8);
            idx[g] = (int)(v & 511); sign7(v >> 9, neg + 8 * g);
        }
        break;
    case T_IQ2_S:
        for (g = 0; g < 32; g++) {
            idx[g] = (int)b[2 + g] | (((b[66 + (g >> 2)] >> (2 * (g & 3))) & 3) << 8);
            for (j = 0; j < 8; j++) neg[8 * g + j] = (uint8_t)((b[34 + g] >> j) & 1);
        }
        break;
    default:                                         /* T_IQ3_S_R */
        for (w = 0; w < 256; w++) neg[w] = (uint8_t)((b[74 + (w >> 3)] >> (w & 7)) & 1);
        for (g = 0; g < 64; g++) idx[g] = (int)b[2 + g] | (((b[66 + (g >> 3)] >> (g & 7)) & 1) << 8);
    }
}

/* inverse of cb_get; the sub-block multipliers (the law) are already in the block and are kept */
static void cb_put(const cbk *k, uint8_t *b, const uint8_t *neg, const int *idx) {
    int g, w, j;
    switch (k->t) {
    case T_IQ2_XXS: case T_IQ3_XXS:
        for (int s = 0; s < 8; s++) {
            uint8_t *p = (k->t == T_IQ2_XXS) ? b + 2 + 8 * s + 4 : b + 66 + 4 * s;
            uint32_t aux = rd32(p) & 0xF0000000u;
            for (int q = 0; q < 4; q++) aux |= (uint32_t)pack7(neg + 8 * (4 * s + q)) << (7 * q);
            wr32(p, aux);
            if (k->t == T_IQ2_XXS) for (int q = 0; q < 4; q++) b[2 + 8 * s + q] = (uint8_t)idx[4 * s + q];
        }
        if (k->t == T_IQ3_XXS) for (g = 0; g < 64; g++) b[2 + g] = (uint8_t)idx[g];
        break;
    case T_IQ2_XS:
        for (g = 0; g < 32; g++) {
            unsigned v = ((unsigned)idx[g] & 511) | (pack7(neg + 8 * g) << 9);
            b[2 + 2 * g] = (uint8_t)v; b[3 + 2 * g] = (uint8_t)(v >> 8);
        }
        break;
    case T_IQ2_S:
        memset(b + 66, 0, 8);
        for (g = 0; g < 32; g++) {
            unsigned sg = 0;
            for (j = 0; j < 8; j++) sg |= (unsigned)(neg[8 * g + j] & 1) << j;
            b[2 + g] = (uint8_t)(idx[g] & 255); b[34 + g] = (uint8_t)sg;
            b[66 + (g >> 2)] |= (uint8_t)(((idx[g] >> 8) & 3) << (2 * (g & 3)));
        }
        break;
    default:                                         /* T_IQ3_S_R */
        memset(b + 66, 0, 8); memset(b + 74, 0, 32);
        for (w = 0; w < 256; w++) b[74 + (w >> 3)] |= (uint8_t)((neg[w] & 1) << (w & 7));
        for (g = 0; g < 64; g++) { b[2 + g] = (uint8_t)(idx[g] & 255); b[66 + (g >> 3)] |= (uint8_t)(((idx[g] >> 8) & 1) << (g & 7)); }
    }
}

static void cb_psign(const cbk *k, const float *ref, uint8_t *pn) {
    for (int w = 0; w < 256; w++) pn[w] = ref[w] < 0.0f;
    if (!k->par) return;
    for (int g = 0; g < 32; g++) {
        const float *x = ref + 8 * g; int nn = 0, im = 0;
        for (int j = 0; j < 8; j++) nn += pn[8 * g + j];
        if (!(nn & 1)) continue;
        float mn = x[0] * x[0];
        for (int j = 1; j < 8; j++) { float ax = x[j] * x[j]; if (ax < mn) { mn = ax; im = j; } }
        pn[8 * g + im] ^= 1;
    }
}

/* the group as a fixed-point point y (1/fp of a codebook unit), the candidate rows of its lattice point, and the
 * tables T that give the squared distance from y to any codebook row as four lookups (CBD) */
static const int16_t *cb_point(const cbk *k, const float *ref, const uint8_t *neg, float db, int32_t T[4][9]) {
    int key = 0, mul = 1, yf[8], nlev = k->nlev; float inv = (db != 0.0f) ? 1.0f / db : 0.0f, fp = (float)k->fp, lim = 8176.0f / fp;
    for (int j = 0; j < k->gw; j++) {
        float v = neg[j] ? -ref[j] : ref[j], t = v * inv;
        if (!(t == t)) t = 0.0f;                                     /* not a number -> 0 */
        if (t > lim) t = lim;
        if (t < -lim) t = -lim;
        yf[j] = (int)rintf(t * fp);
        int L = 0;
        for (int l = 0; l + 1 < nlev; l++) L += yf[j] > k->mid[l];
        key += L * mul; mul *= nlev;
    }
    if (k->gw == 4) {
        for (int j = 0; j < 4; j++) for (int l = 0; l < nlev; l++) { int e = yf[j] - k->lfp[l]; T[j][l] = e * e; }
    } else {
        for (int q = 0; q < 4; q++) {
            int32_t a[3], b[3];
            for (int l = 0; l < 3; l++) { int e = yf[2 * q] - k->lfp[l], g = yf[2 * q + 1] - k->lfp[l]; a[l] = e * e; b[l] = g * g; }
            for (int y = 0; y < 3; y++) for (int x = 0; x < 3; x++) T[q][x + 3 * y] = a[x] + b[y];
        }
    }
    return k->lut + (size_t)key * (size_t)k->K;
}
#define CBD(k, T, row) (T[0][(k)->sub[4 * (row)]] + T[1][(k)->sub[4 * (row) + 1]] + T[2][(k)->sub[4 * (row) + 2]] + T[3][(k)->sub[4 * (row) + 3]])

static int64_t cb_encode1(const cbk *k, const uint8_t *b, const float *ref, int16_t *res) {
    uint8_t neg[256], pn[256]; int idx[64]; float a[256], c[256]; int32_t T[4][9];
    int gw = k->gw, K = k->K, ngr = 256 / gw, nsg = k->par ? 224 : 256, g, j, i; int64_t z = 0;
    cb_get(k, b, neg, idx); cb_psign(k, ref, pn); law(k->t, b, a, c);
    if (k->par) { for (g = 0; g < 32; g++) for (j = 0; j < 7; j++) res[7 * g + j] = (int16_t)(neg[8 * g + j] ^ pn[8 * g + j]); }
    else for (j = 0; j < 256; j++) res[j] = (int16_t)(neg[j] ^ pn[j]);
    for (g = 0; g < ngr; g++) {
        const int16_t *cand = cb_point(k, ref + g * gw, neg + g * gw, a[g * gw], T); int pos = -1, r = 0;
        for (i = 0; i < K; i++) if (cand[i] == idx[g]) { pos = i; break; }
        if (pos < 0) { res[nsg + g] = (int16_t)(K + idx[g]); continue; }
        int32_t da = CBD(k, T, cand[pos]);
        for (i = 0; i < pos; i++) r += CBD(k, T, cand[i]) <= da;
        for (i = pos + 1; i < K; i++) r += CBD(k, T, cand[i]) < da;
        res[nsg + g] = (int16_t)r;
    }
    for (j = 0; j < nsg + ngr; j++) z += res[j] == 0;
    return z;
}

static int cb_decode1(const cbk *k, uint8_t *b, const float *ref, const int16_t *res) {
    uint8_t neg[256], pn[256]; int idx[64]; float a[256], c[256]; int32_t T[4][9], dc[32];
    int gw = k->gw, K = k->K, ngr = 256 / gw, nsg = k->par ? 224 : 256, g, j, i;
    cb_psign(k, ref, pn); law(k->t, b, a, c);
    for (j = 0; j < nsg; j++) if (res[j] & ~1) return -1;
    if (k->par) for (g = 0; g < 32; g++) {
        unsigned par = 0;
        for (j = 0; j < 7; j++) { neg[8 * g + j] = (uint8_t)(pn[8 * g + j] ^ res[7 * g + j]); par ^= neg[8 * g + j]; }
        neg[8 * g + 7] = (uint8_t)par;
    } else for (j = 0; j < 256; j++) neg[j] = (uint8_t)(pn[j] ^ res[j]);
    for (g = 0; g < ngr; g++) {
        int code = res[nsg + g];
        if (code < 0 || code >= K + k->ng) return -1;
        if (code >= K) { idx[g] = code - K; continue; }
        const int16_t *cand = cb_point(k, ref + g * gw, neg + g * gw, a[g * gw], T); int pick = 0;
        for (i = 0; i < K; i++) dc[i] = CBD(k, T, cand[i]);
        if (code == 0) { for (i = 1; i < K; i++) if (dc[i] < dc[pick]) pick = i; }
        else for (pick = 0; pick < K; pick++) {
            int r = 0;
            for (i = 0; i < K; i++) if (i != pick) r += (dc[i] < dc[pick]) || (dc[i] == dc[pick] && i < pick);
            if (r == code) break;
        }
        if (pick >= K) return -1;
        idx[g] = cand[pick];
    }
    cb_put(k, b, neg, idx);
    return 0;
}

static void cb_dequant1(const cbk *k, const uint8_t *b, float *y) {
    uint8_t neg[256]; int idx[64]; float a[256], c[256];
    cb_get(k, b, neg, idx); law(k->t, b, a, c);
    for (int w = 0; w < 256; w++) {
        float v = a[w] * (float)k->grid[(size_t)idx[w / k->gw] * (size_t)k->gw + (size_t)(w % k->gw)];
        y[w] = neg[w] ? -v : v;
    }
}

/* ---------------------------------------------------------------- IQ1_S and IQ1_M: the rows of the codebook are signed
 * (8 values in -1, 0, 1; the table keeps them + 1) and a weight is step * (row value + shift), shift = +-1/8 for a
 * whole 32-weight sub-block (IQ1_S) or for one group of 8 (IQ1_M). Codes of a block: one shift code for each unit
 * (stored shift XOR predicted shift), then one rank code for each group, as for the other codebook types.
 * Predicted shift: the one that leaves the smaller squared rounding error of the unit on the lattice -1, 0, 1
 * (integers, 1/64 of a step; a tie predicts +1/8). The rank uses the STORED shift. */
static int iq1_fix(float x, float inv) {             /* x / step in 1/64, bounded; not a number -> 0 */
    float t = x * inv;
    if (!(t == t)) t = 0.0f;
    if (t > 127.0f) t = 127.0f;
    if (t < -127.0f) t = -127.0f;
    return (int)rintf(t * 64.0f);
}

static void iq1_get(const cbk *k, const uint8_t *b, uint8_t *dn, int *idx) {       /* shift sign (1 = -1/8) and row of each group */
    if (k->t == T_IQ1_S) {
        for (int s = 0; s < 8; s++) {
            unsigned qh = (unsigned)b[34 + 2 * s] | ((unsigned)b[35 + 2 * s] << 8);
            for (int q = 0; q < 4; q++) { idx[4 * s + q] = (int)b[2 + 4 * s + q] | (int)(((qh >> (3 * q)) & 7) << 8); dn[4 * s + q] = (uint8_t)(qh >> 15); }
        }
    } else {
        for (int g = 0; g < 32; g++) {
            unsigned nib = (b[32 + (g >> 1)] >> (4 * (g & 1))) & 15;
            idx[g] = (int)b[g] | (int)((nib & 7) << 8); dn[g] = (uint8_t)(nib >> 3);
        }
    }
}

static void iq1_put(const cbk *k, uint8_t *b, const uint8_t *dn, const int *idx) {  /* the multipliers (the law) are kept */
    if (k->t == T_IQ1_S) {
        for (int s = 0; s < 8; s++) {
            unsigned qh = ((unsigned)(b[35 + 2 * s] & 0x70) << 8) | ((unsigned)(dn[4 * s] & 1) << 15);
            for (int q = 0; q < 4; q++) { qh |= (unsigned)((idx[4 * s + q] >> 8) & 7) << (3 * q); b[2 + 4 * s + q] = (uint8_t)(idx[4 * s + q] & 255); }
            b[34 + 2 * s] = (uint8_t)qh; b[35 + 2 * s] = (uint8_t)(qh >> 8);
        }
    } else {
        for (int g = 0; g < 32; g++) b[g] = (uint8_t)(idx[g] & 255);
        for (int i = 0; i < 16; i++) {
            unsigned lo = (unsigned)((idx[2 * i] >> 8) & 7) | ((unsigned)(dn[2 * i] & 1) << 3), hi = (unsigned)((idx[2 * i + 1] >> 8) & 7) | ((unsigned)(dn[2 * i + 1] & 1) << 3);
            b[32 + i] = (uint8_t)(lo | (hi << 4));
        }
    }
}

static void iq1_pshift(const cbk *k, const float *ref, const float *a, uint8_t *pd) {   /* predicted shift sign of each group */
    int un = (k->t == T_IQ1_S) ? 32 : 8;
    for (int u = 0; u < 256 / un; u++) {
        int64_t ep = 0, em = 0;
        for (int w = u * un; w < u * un + un; w++) {
            int y = iq1_fix(ref[w], (a[w] != 0.0f) ? 1.0f / a[w] : 0.0f);
            for (int sgn = 0; sgn < 2; sgn++) {
                int t = y + (sgn ? 8 : -8), e0 = t + 64, e2 = t - 64; int64_t e = (int64_t)t * t, x0 = (int64_t)e0 * e0, x2 = (int64_t)e2 * e2;
                if (x0 < e) e = x0;
                if (x2 < e) e = x2;
                if (sgn) em += e; else ep += e;
            }
        }
        for (int g = u * un / 8; g < (u * un + un) / 8; g++) pd[g] = (uint8_t)(em < ep);
    }
}

/* the group, shifted, as a fixed-point point on levels 0, 64, 128; candidate rows and distance tables as in cb_point */
static const int16_t *iq1_point(const cbk *k, const float *ref, float db, int dneg, int32_t T[4][9]) {
    int key = 0, mul = 1, yf[8]; float inv = (db != 0.0f) ? 1.0f / db : 0.0f;
    for (int j = 0; j < 8; j++) {
        yf[j] = iq1_fix(ref[j], inv) + (dneg ? 8 : -8) + 64;
        key += ((yf[j] > k->mid[0]) + (yf[j] > k->mid[1])) * mul; mul *= 3;
    }
    for (int q = 0; q < 4; q++) {
        int32_t a[3], b[3];
        for (int l = 0; l < 3; l++) { int e = yf[2 * q] - k->lfp[l], g = yf[2 * q + 1] - k->lfp[l]; a[l] = e * e; b[l] = g * g; }
        for (int y = 0; y < 3; y++) for (int x = 0; x < 3; x++) T[q][x + 3 * y] = a[x] + b[y];
    }
    return k->lut + (size_t)key * (size_t)k->K;
}

static int64_t iq1_encode1(const cbk *k, const uint8_t *b, const float *ref, int16_t *res) {
    uint8_t dn[32], pd[32]; int idx[32]; float a[256], c[256]; int32_t T[4][9];
    int K = k->K, nsg = (k->t == T_IQ1_S) ? 8 : 32, g, i; int64_t z = 0;
    iq1_get(k, b, dn, idx); law(k->t, b, a, c); iq1_pshift(k, ref, a, pd);
    for (g = 0; g < nsg; g++) { int u = (nsg == 8) ? 4 * g : g; res[g] = (int16_t)(dn[u] ^ pd[u]); }
    for (g = 0; g < 32; g++) {
        const int16_t *cand = iq1_point(k, ref + 8 * g, a[8 * g], dn[g], T); int pos = -1, r = 0;
        for (i = 0; i < K; i++) if (cand[i] == idx[g]) { pos = i; break; }
        if (pos < 0) { res[nsg + g] = (int16_t)(K + idx[g]); continue; }
        int32_t da = CBD(k, T, cand[pos]);
        for (i = 0; i < pos; i++) r += CBD(k, T, cand[i]) <= da;
        for (i = pos + 1; i < K; i++) r += CBD(k, T, cand[i]) < da;
        res[nsg + g] = (int16_t)r;
    }
    for (g = 0; g < nsg + 32; g++) z += res[g] == 0;
    return z;
}

static int iq1_decode1(const cbk *k, uint8_t *b, const float *ref, const int16_t *res) {
    uint8_t dn[32], pd[32]; int idx[32]; float a[256], c[256]; int32_t T[4][9], dc[64];
    int K = k->K, nsg = (k->t == T_IQ1_S) ? 8 : 32, g, i;
    law(k->t, b, a, c); iq1_pshift(k, ref, a, pd);
    for (g = 0; g < nsg; g++) if (res[g] & ~1) return -1;
    for (g = 0; g < 32; g++) { int u = (nsg == 8) ? g / 4 : g, pu = (nsg == 8) ? 4 * (g / 4) : g; dn[g] = (uint8_t)(pd[pu] ^ res[u]); }
    for (g = 0; g < 32; g++) {
        int code = res[nsg + g], pick = 0;
        if (code < 0 || code >= K + k->ng) return -1;
        if (code >= K) { idx[g] = code - K; continue; }
        const int16_t *cand = iq1_point(k, ref + 8 * g, a[8 * g], dn[g], T);
        for (i = 0; i < K; i++) dc[i] = CBD(k, T, cand[i]);
        if (code == 0) { for (i = 1; i < K; i++) if (dc[i] < dc[pick]) pick = i; }
        else for (pick = 0; pick < K; pick++) {
            int r = 0;
            for (i = 0; i < K; i++) if (i != pick) r += (dc[i] < dc[pick]) || (dc[i] == dc[pick] && i < pick);
            if (r == code) break;
        }
        if (pick >= K) return -1;
        idx[g] = cand[pick];
    }
    iq1_put(k, b, dn, idx);
    return 0;
}

static void iq1_dequant1(const cbk *k, const uint8_t *b, float *y) {
    uint8_t dn[32]; int idx[32]; float a[256], c[256];
    iq1_get(k, b, dn, idx); law(k->t, b, a, c);
    for (int w = 0; w < 256; w++)
        y[w] = a[w] * ((float)((int)k->grid[(size_t)idx[w / 8] * 8 + (size_t)(w % 8)] - 1) + (dn[w / 8] ? -0.125f : 0.125f));
}

/* ---- codes as the quantiser itself computed them (Q8_0, Q4_0, Q4_1, Q5_0, Q5_1 without an importance matrix).
 * ggml rounds with its UNROUNDED scale (d = max / -8 ..., id = 1 / d) and stores d as fp16; `predict` above divides by
 * the stored fp16 value, which moves a weight across a rounding boundary now and then (measured on a static file:
 * 0.14 % of Q5_0 and 0.29 % of Q5_1 codes). When the scale recomputed from the reference gives exactly the stored
 * fp16 law, the block's codes are computed ggml's way; otherwise by `predict`. cq: bit 63 switches this on, bit 62
 * says the build fused x * id + c (the other bits are unused here). */
static uint16_t f2h(float f);
static void predict_q(int t, const uint8_t *b, const float *ref, int16_t *p, uint64_t cq) {
    int w;
    if (!(cq >> 63)) { predict(t, b, ref, p); return; }
#define QF(a, bb, c) (((cq >> 62) & 1) ? __builtin_fmaf((a), (bb), (c)) : (a) * (bb) + (c))
    switch (t) {
    case T_Q8_0: {
        float amax = 0.0f, d, id;
        for (w = 0; w < 32; w++) { float v = fabsf(ref[w]); if (v > amax) amax = v; }
        d = amax / 127.0f; id = d != 0.0f ? 1.0f / d : 0.0f;
        if (f2h(d) != (uint16_t)(b[0] | (b[1] << 8))) break;
        for (w = 0; w < 32; w++) { float r = roundf(ref[w] * id); p[w] = (int16_t)(r < -128.0f ? -128 : (r > 127.0f ? 127 : (int)r)); }
        return;
    }
    case T_Q4_0: case T_Q5_0: {
        float amax = 0.0f, max = 0.0f, d, id, half = (t == T_Q4_0) ? 8.5f : 16.5f; int top = (t == T_Q4_0) ? 15 : 31;
        for (w = 0; w < 32; w++) { float v = ref[w]; if (amax < fabsf(v)) { amax = fabsf(v); max = v; } }
        d = max / ((t == T_Q4_0) ? -8.0f : -16.0f); id = d != 0.0f ? 1.0f / d : 0.0f;
        if (f2h(d) != (uint16_t)(b[0] | (b[1] << 8))) break;
        for (w = 0; w < 32; w++) {
            float x0 = QF(ref[w], id, half); int xi = (x0 >= -128.0f && x0 < 128.0f) ? (int)(int8_t)x0 : 0;
            p[w] = (int16_t)((xi < top ? xi : top) & top);
        }
        return;
    }
    case T_Q4_1: case T_Q5_1: {
        float mn = 3.402823466e38f, mx = -3.402823466e38f, d, id; int top = (t == T_Q4_1) ? 15 : 31;
        for (w = 0; w < 32; w++) { float v = ref[w]; if (v < mn) mn = v; if (v > mx) mx = v; }
        d = (mx - mn) / (float)top; id = d != 0.0f ? 1.0f / d : 0.0f;
        if (f2h(d) != (uint16_t)(b[0] | (b[1] << 8)) || f2h(mn) != (uint16_t)(b[2] | (b[3] << 8))) break;
        for (w = 0; w < 32; w++) {
            float x0 = QF(ref[w] - mn, id, 0.5f); int xi = (x0 >= 0.0f && x0 < 256.0f) ? (int)x0 : 0;
            p[w] = (int16_t)(t == T_Q4_1 ? (xi < 15 ? xi : 15) : (xi & 31));
        }
        return;
    }
    default: break;
    }
#undef QF
    predict(t, b, ref, p);
}

EXPORT int64_t gq_encode_q(int t, const uint8_t *blocks, int64_t nblk, const float *ref, int16_t *res, uint64_t cq) {
    int bs, wpb, nc, lo, hi; int16_t q[320], p[320]; int64_t zeros = 0;
    if (tinfo(t, &bs, &wpb, &nc, &lo, &hi) || cb_of(t)) return -1;
    for (int64_t i = 0; i < nblk; i++) {
        get_codes(t, blocks + i * bs, q); predict_q(t, blocks + i * bs, ref + i * wpb, p, cq);
        for (int k = 0; k < nc; k++) { int16_t r = (int16_t)(q[k] - p[k]); res[i * nc + k] = r; zeros += (r == 0); }
    }
    return zeros;
}

EXPORT int gq_decode_q(int t, uint8_t *blocks, int64_t nblk, const float *ref, const int16_t *res, uint64_t cq) {
    int bs, wpb, nc, lo, hi; int16_t q[320], p[320];
    if (tinfo(t, &bs, &wpb, &nc, &lo, &hi) || cb_of(t)) return -1;
    for (int64_t i = 0; i < nblk; i++) {
        predict_q(t, blocks + i * bs, ref + i * wpb, p, cq);
        for (int k = 0; k < nc; k++) q[k] = (int16_t)(p[k] + res[i * nc + k]);
        put_codes(t, q, blocks + i * bs);
    }
    return 0;
}

EXPORT int64_t gq_encode(int t, const uint8_t *blocks, int64_t nblk, const float *ref, int16_t *res) {
    int bs, wpb, nc, lo, hi; int16_t q[320], p[320];
    if (tinfo(t, &bs, &wpb, &nc, &lo, &hi)) return -1;
    int64_t zeros = 0; cbk *k = cb_of(t);
    if (k) {
        if (cb_prepare(k)) return -1;
        for (int64_t i = 0; i < nblk; i++) zeros += (k->par >= 2 ? iq1_encode1 : cb_encode1)(k, blocks + i * bs, ref + i * wpb, res + i * nc);
        return zeros;
    }
    for (int64_t i = 0; i < nblk; i++) {
        get_codes(t, blocks + i * bs, q); predict(t, blocks + i * bs, ref + i * wpb, p);
        for (int k = 0; k < nc; k++) { int16_t r = (int16_t)(q[k] - p[k]); res[i * nc + k] = r; zeros += (r == 0); }
    }
    return zeros;
}

EXPORT int gq_decode(int t, uint8_t *blocks, int64_t nblk, const float *ref, const int16_t *res) {
    int bs, wpb, nc, lo, hi; int16_t q[320], p[320]; cbk *k = cb_of(t);
    if (tinfo(t, &bs, &wpb, &nc, &lo, &hi)) return -1;
    if (k) {                                         /* -1: a code no encoder writes (damaged container) */
        if (cb_prepare(k)) return -1;
        for (int64_t i = 0; i < nblk; i++) if ((k->par >= 2 ? iq1_decode1 : cb_decode1)(k, blocks + i * bs, ref + i * wpb, res + i * nc)) return -1;
        return 0;
    }
    for (int64_t i = 0; i < nblk; i++) {
        predict(t, blocks + i * bs, ref + i * wpb, p);
        for (int k = 0; k < nc; k++) q[k] = (int16_t)(p[k] + res[i * nc + k]);
        put_codes(t, q, blocks + i * bs);
    }
    return 0;
}

EXPORT int gq_dequant(int t, const uint8_t *blocks, int64_t nblk, float *out) {
    int bs, wpb, nc, lo, hi; int16_t q[320]; float a[256], c[256]; cbk *k = cb_of(t);
    if (tinfo(t, &bs, &wpb, &nc, &lo, &hi)) return -1;
    if (k) { for (int64_t i = 0; i < nblk; i++) (k->par >= 2 ? iq1_dequant1 : cb_dequant1)(k, blocks + i * bs, out + i * wpb); return 0; }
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
    case T_IQ4_NL: return 1;                         /* [d] */
    case T_IQ4_XS: return 9;                         /* [d, 8 sub-block scales + 32] (6-bit integers) */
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
    case T_IQ4_NL: v[0] = (uint16_t)(b[0] | (b[1] << 8)); break;
    case T_IQ4_XS: {
        unsigned sh = (unsigned)b[2] | ((unsigned)b[3] << 8);
        v[0] = (uint16_t)(b[0] | (b[1] << 8));
        for (j = 0; j < 8; j++) v[1 + j] = (uint16_t)(((b[4 + j / 2] >> (4 * (j & 1))) & 15) | (((sh >> (2 * j)) & 3) << 4));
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
    case T_IQ4_NL: b[0] = (uint8_t)v[0]; b[1] = (uint8_t)(v[0] >> 8); break;
    case T_IQ4_XS: {
        unsigned sh = 0;
        b[0] = (uint8_t)v[0]; b[1] = (uint8_t)(v[0] >> 8); b[4] = b[5] = b[6] = b[7] = 0;
        for (j = 0; j < 8; j++) { b[4 + j / 2] |= (uint8_t)((v[1 + j] & 15) << (4 * (j & 1))); sh |= (unsigned)((v[1 + j] >> 4) & 3) << (2 * j); }
        b[2] = (uint8_t)sh; b[3] = (uint8_t)(sh >> 8);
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
static void iq4_law(int t, const float *x, const float *qw, int usew, uint64_t fz, uint16_t *v, float *sm);

static int sub_scales(int t, const float *x, float *scales, float *mins) {
    int i, j;
    switch (t) {
    case T_IQ4_XS: {
        uint16_t v[9]; float sm[32];
        iq4_law(t, x, 0, 0, 0, v, sm);
        for (j = 0; j < 8; j++) { scales[j] = sm[j]; mins[j] = 0.0f; }
        return 8;
    }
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
    case T_IQ4_XS: {
        if (!(d != 0.0f) || !(d == d)) return;
        for (j = 0; j < 8; j++) {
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
    case T_IQ4_NL: case T_IQ4_XS: { float sm2[32]; iq4_law(t, x, 0, 0, 0, v, sm2); } break;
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
    case T_IQ4_NL: case T_IQ4_XS: iq4_law(t, x, 0, 0, 0, v, sm); break;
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
    case T_IQ4_NL: case T_IQ4_XS: iq4_law(t, x, 0, 0, 0, v, sm); break;     /* the search of these types is 16 passes: no cheaper form */
    default: break;
    }
}

/* ---------------------------------------------------------------- the law of an importance-matrix quant
 * With an importance matrix ggml runs another search than the one above (ggml-quants.c, quantize_row_*_impl):
 *   Q4_K / Q5_K  weights qw[column] * sqrt(sigma2 + x^2), sigma2 = 2 * sum(x^2) / 256 over the block; the sub-block
 *                search make_qkx3 with (-0.9, 0.05, 36 steps); the block scale and the 6-bit integers from
 *                make_qp_quants, a weighted fit with the sub-block weight sums.
 *   Q6_K         make_qx_quants with the weights qw[column] alone.
 * qw: one importance value for each weight of the block (the matrix row tiled along the tensor), or NULL = all equal.
 * Same outputs as law_pred_sm: the canonical law integers and the sub-block scales / mins for law_cond_sm. */
/* ---- the same searches as a build with fused multiply-adds computes them. ggml is usually compiled with contraction
 * allowed, and then a * b + c is ONE rounding wherever the compiler chose to fuse - also inside nearest_int, whose first
 * step is an addition. Which products are fused depends on the compiler, so the set is DATA: a 64-bit mask `fz`, one
 * bit a site (below), kept in the container for each tensor. fz = 0 is plain arithmetic. Every fused operation is
 * written out (__builtin_fmaf): this file compiles with contraction off and gives the same bits with every compiler.
 * Measured on real importance-matrix files (research/codec_free/PREDICTION_imxlaw.md): the whole Q4_K law of a block
 * is reproduced for 95.1 % of the blocks with fz = 0 and 99.99 % with the mask found by search (FZ_GCC below).
 * Sites: 0 sum(x^2) of the block; 1 sigma2 + x^2 under the root; make_qkx3: 2 sum_x, 3 nearest_int of the first
 * rounding, 4 scale*L+min, 5 the error sum, 6 rmin+rdelta*is, 7 nearest_int in the step loop, 8 sum_l, 9 sum_l2,
 * 10 sum_xl, 11/12 D (left / right product), 13/14 the scale numerator, 15/16 the min numerator, 17 scale*L+min of a
 * step, 18 its error sum; make_qp_quants: 19 first nearest_int, 20 x-scale*L, 21 its error sum, 22 0.1*is+nmax,
 * 23 nearest_int of a step, 24 x-scale*l, 25 its error sum, 26 final nearest_int, 27 sumlx, 28 suml2, 29/30 the two
 * leave-one-out sums, 31/32 their updates; 40 the step loop in master's form (v > 0 ? nearest_int(min(v, nmax)) : 0);
 * 41 21 steps instead of 36 (older releases); make_qx_quants: 48 first nearest_int, 49 sumlx, 50 suml2,
 * 51 nmax+0.1*is, 52 nearest_int of a step, 53 sumlx, 54 suml2 of a step, 55 nearest_int when the integers are kept;
 * 58 nearest_int of the Q6_K scale integers; IQ4: 59 the sum of w*q*x, 60 the sum of w*q*q, 61 nearest_int of an
 * IQ4_XS scale; the plain search (law_pred_fz): 33 the sum of x^2 of a sub-block, 34 / 35 nearest_int of a scale / a min. */
#define ZB(k) ((fz >> (k)) & 1)
#define FA(k, a, b, c) (ZB(k) ? __builtin_fmaf((a), (b), (c)) : (a) * (b) + (c))         /* a * b + c */
#define FS(k, a, b, c) (ZB(k) ? __builtin_fmaf(-(a), (b), (c)) : (c) - (a) * (b))        /* c - a * b */
static int zni(uint64_t fz, int k, float a, float b) {                                    /* nearest_int(a * b) */
    float val = ZB(k) ? __builtin_fmaf(a, b, 12582912.0f) : a * b + 12582912.0f; int i;
    memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}
static float zdif(uint64_t fz, int kl, int kr, float a, float b, float c, float d) {      /* a * b - c * d */
    if (ZB(kl)) return __builtin_fmaf(a, b, -(c * d));
    if (ZB(kr)) return __builtin_fmaf(-c, d, a * b);
    return a * b - c * d;
}

static float z_qkx2(uint64_t fz, int n, int nmax, const float *x, const float *w, float *the_min, float rmin, float rdelta, int nstep, int mad_, uint8_t *Lout) {
    float min = x[0], max = x[0], sum_w = w[0], sum_x = w[0] * x[0], iscale, scale, best_mad = 0.0f;
    int i, is; uint8_t Laux[32], Lprev[32];
    for (i = 1; i < n; i++) {
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
        sum_w += w[i]; sum_x = FA(2, w[i], x[i], sum_x);
    }
    if (min > 0.0f) min = 0.0f;
    if (max <= min) { if (Lout) memset(Lout, 0, (size_t)n); *the_min = -min; return 0.0f; }
    iscale = (float)nmax / (max - min); scale = 1.0f / iscale;
    for (i = 0; i < n; i++) {
        int l = zni(fz, 3, iscale, x[i] - min); float diff;
        l = l < 0 ? 0 : (l > nmax ? nmax : l);
        if (Lout) Lout[i] = (uint8_t)l;
        diff = FA(4, scale, (float)l, min) - x[i]; diff = mad_ ? fabsf(diff) : diff * diff; best_mad = FA(5, w[i], diff, best_mad);
    }
    for (is = 0; is <= nstep; is++) {
        float sum_l = 0.0f, sum_l2 = 0.0f, sum_xl = 0.0f, D;
        iscale = (FA(6, rdelta, (float)is, rmin) + (float)nmax) / (max - min);
        for (i = 0; i < n; i++) {
            int l;
            if (ZB(40)) { float v = iscale * (x[i] - min); if (v > 0.0f) { if (v > (float)nmax) v = (float)nmax; l = near_int(v); } else l = 0; }
            else { l = zni(fz, 7, iscale, x[i] - min); l = l < 0 ? 0 : (l > nmax ? nmax : l); }
            Laux[i] = (uint8_t)l;
        }
        /* the same integers as the step before give the same sums, the same fit and the same error: it was either taken
         * (then the error is not below itself) or refused (then it is refused again). Skipping changes no result. */
        if (is > 0 && memcmp(Laux, Lprev, (size_t)n) == 0) continue;
        memcpy(Lprev, Laux, (size_t)n);
        for (i = 0; i < n; i++) {
            float l = (float)Laux[i], wl = w[i] * l;
            sum_l = FA(8, w[i], l, sum_l); sum_l2 = FA(9, wl, l, sum_l2); sum_xl = FA(10, wl, x[i], sum_xl);
        }
        D = zdif(fz, 11, 12, sum_w, sum_l2, sum_l, sum_l);
        if (D > 0.0f) {
            float this_scale = zdif(fz, 13, 14, sum_w, sum_xl, sum_x, sum_l) / D, this_min = zdif(fz, 15, 16, sum_l2, sum_x, sum_l, sum_xl) / D, mad = 0.0f;
            if (this_min > 0.0f) { this_min = 0.0f; this_scale = sum_xl / sum_l2; }
            for (i = 0; i < n; i++) { float diff = FA(17, this_scale, (float)Laux[i], this_min) - x[i]; diff = mad_ ? fabsf(diff) : diff * diff; mad = FA(18, w[i], diff, mad); }
            if (mad < best_mad) { best_mad = mad; scale = this_scale; min = this_min; if (Lout) memcpy(Lout, Laux, (size_t)n); }
        }
    }
    *the_min = -min;
    return scale;
}
static float z_qkx(uint64_t fz, int n, int nmax, const float *x, const float *w, float *the_min, float rmin, float rdelta, int nstep, int mad_) {
    return z_qkx2(fz, n, nmax, x, w, the_min, rmin, rdelta, nstep, mad_, 0);
}

static float z_qp(uint64_t fz, int n, int nmax, const float *x, int *L, const float *w) {
    float max = 0.0f, iscale, scale, best_mse = 0.0f, sumlx = 0.0f, suml2 = 0.0f;
    int i, is, itry;
    for (i = 0; i < n; i++) if (x[i] > max) max = x[i];
    if (max < 1e-15f) { for (i = 0; i < n; i++) L[i] = 0; return 0.0f; }
    iscale = (float)nmax / max;
    for (i = 0; i < n; i++) L[i] = zni(fz, 19, iscale, x[i]);
    scale = 1.0f / iscale;
    for (i = 0; i < n; i++) { float diff = FS(20, scale, (float)L[i], x[i]); best_mse = FA(21, w[i] * diff, diff, best_mse); }
    for (is = -4; is <= 4; is++) {
        float iscale_is, scale_is, mse = 0.0f;
        if (is == 0) continue;
        iscale_is = FA(22, 0.1f, (float)is, (float)nmax) / max; scale_is = 1.0f / iscale_is;
        for (i = 0; i < n; i++) {
            int l = zni(fz, 23, iscale_is, x[i]); float diff;
            if (l > nmax) l = nmax;
            diff = FS(24, scale_is, (float)l, x[i]); mse = FA(25, w[i] * diff, diff, mse);
        }
        if (mse < best_mse) { best_mse = mse; iscale = iscale_is; }
    }
    for (i = 0; i < n; i++) {
        int l = zni(fz, 26, iscale, x[i]);
        if (l > nmax) l = nmax;
        L[i] = l; sumlx = FA(27, w[i] * x[i], (float)l, sumlx); suml2 = FA(28, w[i] * (float)l, (float)l, suml2);
    }
    for (itry = 0; itry < 5; itry++) {
        int n_changed = 0;
        for (i = 0; i < n; i++) {
            float slx = FS(29, w[i] * x[i], (float)L[i], sumlx), sl2 = FS(30, w[i] * (float)L[i], (float)L[i], suml2);
            if (slx > 0.0f && sl2 > 0.0f) {
                int new_l = near_int(x[i] * sl2 / slx);
                if (new_l > nmax) new_l = nmax;
                if (new_l != L[i]) {
                    slx = FA(31, w[i] * x[i], (float)new_l, slx); sl2 = FA(32, w[i] * (float)new_l, (float)new_l, sl2);
                    if (slx * slx * suml2 > sumlx * sumlx * sl2) { L[i] = new_l; sumlx = slx; suml2 = sl2; n_changed++; }
                }
            }
        }
        if (!n_changed) break;
    }
    return suml2 > 0.0f ? sumlx / suml2 : 0.0f;
}

static float z_qx(uint64_t fz, int n, int nmax, const float *x, const float *qw, int *L, int wx2) {   /* make_qx_quants(rmse_type 1, qw); wx2: no qw -> x^2 */
    float max = 0.0f, amax = 0.0f, iscale, sumlx = 0.0f, suml2 = 0.0f, scale, best;
    int i, is;
    for (i = 0; i < n; i++) { float ax = fabsf(x[i]); if (ax > amax) { amax = ax; max = x[i]; } }
    if (amax < 1e-15f) { if (L) for (i = 0; i < n; i++) L[i] = 0; return 0.0f; }
    iscale = -(float)nmax / max;
    for (i = 0; i < n; i++) {
        int l = zni(fz, 48, iscale, x[i]); float ww = qw ? qw[i] : (wx2 ? x[i] * x[i] : 1.0f);
        l = l < -nmax ? -nmax : (l > nmax - 1 ? nmax - 1 : l);
        if (L) L[i] = l + nmax;
        sumlx = FA(49, ww * x[i], (float)l, sumlx); suml2 = FA(50, ww * (float)l, (float)l, suml2);
    }
    scale = suml2 != 0.0f ? sumlx / suml2 : 0.0f;
    best = scale * sumlx;
    for (is = -9; is <= 9; is++) {
        if (is == 0) continue;
        iscale = -FA(51, 0.1f, (float)is, (float)nmax) / max;
        sumlx = suml2 = 0.0f;
        for (i = 0; i < n; i++) {
            int l = zni(fz, 52, iscale, x[i]); float ww = qw ? qw[i] : (wx2 ? x[i] * x[i] : 1.0f);
            l = l < -nmax ? -nmax : (l > nmax - 1 ? nmax - 1 : l);
            sumlx = FA(53, ww * x[i], (float)l, sumlx); suml2 = FA(54, ww * (float)l, (float)l, suml2);
        }
        if (suml2 > 0.0f && sumlx * sumlx > best * suml2) {
            if (L) for (i = 0; i < n; i++) { int l = zni(fz, 55, iscale, x[i]); L[i] = nmax + (l < -nmax ? -nmax : (l > nmax - 1 ? nmax - 1 : l)); }
            scale = sumlx / suml2; best = scale * sumlx;
        }
    }
    return scale;
}

/* quantize_row_iq4_nl_impl: the scale of one 32-weight block. A first guess from the largest weight, then (ntry >= 0)
 * 2 * ntry + 1 other inverse scales; each is judged by the weighted fit of the 16 table values. Sites: 59 the sum of
 * w*q*x, 60 the sum of w*q*q. */
static float z_iq4(uint64_t fz, const float *xb, const float *w, int ntry) {
    float mid[15], amax = 0.0f, max = 0.0f, d, best, idt, sqx = 0.0f, sq2 = 0.0f;
    int j, k, t;
    for (k = 0; k < 15; k++) mid[k] = 0.5f * (KV4[k] + KV4[k + 1]);
    for (j = 0; j < 32; j++) { float ax = fabsf(xb[j]); if (ax > amax) { amax = ax; max = xb[j]; } }
    if (amax < 1e-15f) return 0.0f;
    d = ntry > 0 ? -max / KV4[0] : max / KV4[0];
    idt = 1.0f / d;
    for (j = 0; j < 32; j++) {
        float xv = idt * xb[j], q, wq; int l = 15;
        for (k = 0; k < 15; k++) l -= xv < mid[k];
        q = KV4[l]; wq = w[j] * q;
        sqx = FA(59, wq, xb[j], sqx); sq2 = FA(60, wq, q, sq2);
    }
    d = sq2 > 0.0f ? sqx / sq2 : 0.0f; best = d * sqx;
    for (t = 1; t < (ntry >= 0 ? 2 * ntry + 2 : 1); t++) {
        idt = ((float)(t - 1 - ntry) + KV4[0]) / max; sqx = sq2 = 0.0f;
        for (j = 0; j < 32; j++) {
            float xv = idt * xb[j], q, wq; int l = 15;
            for (k = 0; k < 15; k++) l -= xv < mid[k];
            q = KV4[l]; wq = w[j] * q;
            sqx = FA(59, wq, xb[j], sqx); sq2 = FA(60, wq, q, sq2);
        }
        if (sq2 > 0.0f && sqx * sqx > best * sq2) { d = sqx / sq2; best = d * sqx; }
    }
    return d;
}

/* the law of an IQ4_NL block ([d]) or an IQ4_XS block ([d, 8 scales + 32]) as ggml's quantiser writes it.
 * usew 0: no importance matrix - the same search with weights x^2 (measured on a static file: a first-guess-only
 * form reproduced 40 % of the IQ4_NL blocks, the search 99.9 %+).
 * usew 1: weights qw * sqrt(sigma2 + x^2), sigma2 = 2 * sum(x^2) / n over the block. Site 61: nearest_int of a scale. */
static void iq4_law(int t, const float *x, const float *qw, int usew, uint64_t fz, uint16_t *v, float *sm) {
    int nsb = (t == T_IQ4_NL) ? 1 : 8, n = 32 * nsb, ntry = 7, ib, j;   /* llama-quantize always searches (ntry 7); the first-guess-only form is ggml's row test function */
    float sigma2 = 0.0f, w[32], scales[8], max_scale = 0.0f, amax_scale = 0.0f, d, id;
    for (j = 0; j < 32; j++) sm[j] = 0.0f;
    if (usew) { for (j = 0; j < n; j++) sigma2 = FA(0, x[j], x[j], sigma2); sigma2 *= 2.0f / (float)n; }
    for (ib = 0; ib < nsb; ib++) {
        const float *xb = x + 32 * ib; float a;
        if (usew) for (j = 0; j < 32; j++) w[j] = (qw ? qw[32 * ib + j] : 1.0f) * sqrtf(FA(1, xb[j], xb[j], sigma2));
        else for (j = 0; j < 32; j++) w[j] = xb[j] * xb[j];
        scales[ib] = z_iq4(fz, xb, w, ntry); sm[ib] = scales[ib];
        a = fabsf(scales[ib]);
        if (a > amax_scale) { amax_scale = a; max_scale = scales[ib]; }
    }
    if (nsb == 1) { v[0] = f2h(scales[0]); return; }
    d = -max_scale / 32.0f; v[0] = f2h(d); id = d != 0.0f ? 1.0f / d : 0.0f;
    for (ib = 0; ib < 8; ib++) {
        int l = zni(fz, 61, id, scales[ib]);
        v[1 + ib] = (uint16_t)((l < -32 ? -32 : (l > 31 ? 31 : l)) + 32);
    }
}

static int law_pred_w(int t, const float *x, const float *qw, uint64_t fz, uint16_t *v, float *sm) {
    float *scales = sm, *mins = sm + 16;
    int i, j;
    for (i = 0; i < 32; i++) sm[i] = 0.0f;
    switch (t) {
    case T_IQ4_NL: case T_IQ4_XS: iq4_law(t, x, qw, 1, fz, v, sm); return 0;
    case T_Q4_K: case T_Q5_K: {
        int nmax = (t == T_Q4_K) ? 15 : 31, Ls[8], Lm[8];
        float w[32], sw[8], sum_x2 = 0.0f, sigma2, d_block, m_block;
        for (i = 0; i < 256; i++) sum_x2 = FA(0, x[i], x[i], sum_x2);
        sigma2 = 2.0f * sum_x2 / 256.0f;
        for (j = 0; j < 8; j++) {
            float sumw = 0.0f;
            for (i = 0; i < 32; i++) w[i] = (qw ? qw[32 * j + i] : 1.0f) * sqrtf(FA(1, x[32 * j + i], x[32 * j + i], sigma2));
            for (i = 0; i < 32; i++) sumw += w[i];
            sw[j] = sumw;
            scales[j] = z_qkx(fz, 32, nmax, x + 32 * j, w, &mins[j], -0.9f, 0.05f, ZB(41) ? 21 : 36, 0);
        }
        d_block = z_qp(fz, 8, 63, scales, Ls, sw); m_block = z_qp(fz, 8, 63, mins, Lm, sw);
        v[0] = f2h(d_block); v[1] = f2h(m_block);
        for (j = 0; j < 8; j++) { v[2 + j] = (uint16_t)(Ls[j] < 0 ? 0 : (Ls[j] > 63 ? 63 : Ls[j])); v[10 + j] = (uint16_t)(Lm[j] < 0 ? 0 : (Lm[j] > 63 ? 63 : Lm[j])); }
    } return 0;
    case T_Q6_K: {
        float max_scale = 0.0f, max_abs = 0.0f, iscale;
        for (j = 0; j < 16; j++) {
            float s2 = z_qx(fz, 16, 32, x + 16 * j, qw ? qw + 16 * j : 0, 0, 0), a = fabsf(s2);
            scales[j] = s2;
            if (a > max_abs) { max_abs = a; max_scale = s2; }
        }
        if (max_abs < 1e-15f) { v[0] = 0; for (j = 0; j < 16; j++) v[1 + j] = 128; return 0; }
        iscale = -128.0f / max_scale;
        v[0] = f2h(1.0f / iscale);
        for (j = 0; j < 16; j++) {
            int l = zni(fz, 58, iscale, scales[j]);
            if (l > 127) l = 127;
            if (l < -128) l = -128;
            v[1 + j] = (uint16_t)(l + 128);
        }
    } return 0;
    case T_Q2_K: {                                   /* sigma2 = sum(x^2) / 256 here (no factor 2); 4-bit scales and mins from make_qp_quants */
        int Ls[16], Lm[16]; float w[16], sw[16], sum_x2 = 0.0f, sigma2, dm, mm;
        for (i = 0; i < 256; i++) sum_x2 = FA(0, x[i], x[i], sum_x2);
        sigma2 = sum_x2 / 256.0f;
        for (j = 0; j < 16; j++) {
            float sumw = 0.0f;
            for (i = 0; i < 16; i++) w[i] = (qw ? qw[16 * j + i] : 1.0f) * sqrtf(FA(1, x[16 * j + i], x[16 * j + i], sigma2));
            for (i = 0; i < 16; i++) sumw += w[i];
            sw[j] = sumw;
            scales[j] = z_qkx(fz, 16, 3, x + 16 * j, w, &mins[j], -0.9f, 0.05f, ZB(41) ? 21 : 36, 0);
        }
        dm = z_qp(fz, 16, 15, scales, Ls, sw); mm = z_qp(fz, 16, 15, mins, Lm, sw);
        v[0] = f2h(dm); v[1] = f2h(mm);
        for (j = 0; j < 16; j++) { v[2 + j] = (uint16_t)(Ls[j] < 0 ? 0 : (Ls[j] > 15 ? 15 : Ls[j])); v[18 + j] = (uint16_t)(Lm[j] < 0 ? 0 : (Lm[j] > 15 ? 15 : Lm[j])); }
    } return 0;
    case T_Q3_K: {                                   /* sub-block scales and the block scale both from make_qx_quants with weights */
        int Ls[16]; float w[16], sw[16], sum_x2 = 0.0f, sigma2, d_block;
        for (i = 0; i < 256; i++) sum_x2 = FA(0, x[i], x[i], sum_x2);
        sigma2 = 2.0f * sum_x2 / 256.0f;
        for (j = 0; j < 16; j++) {
            float sumw = 0.0f;
            for (i = 0; i < 16; i++) w[i] = (qw ? qw[16 * j + i] : 1.0f) * sqrtf(FA(1, x[16 * j + i], x[16 * j + i], sigma2));
            for (i = 0; i < 16; i++) sumw += w[i];
            sw[j] = sumw;
            scales[j] = z_qx(fz, 16, 4, x + 16 * j, w, 0, 0);
        }
        d_block = z_qx(fz, 16, 32, scales, sw, Ls, 0);
        v[0] = f2h(d_block);
        for (j = 0; j < 16; j++) v[1 + j] = (uint16_t)(Ls[j] < 0 ? 0 : (Ls[j] > 63 ? 63 : Ls[j]));
    } return 0;
    default: return -1;
    }
}

/* ---- Q4_0 / Q5_0 / Q4_1 / Q5_1 made WITH an importance matrix (quantize_row_q4_0_impl ...): one search a block of 32
 * with weights qw * sqrt(sigma2 + x^2), where sigma2 = sum(x^2) / columns over the whole ROW of the tensor; the codes are
 * the integers of that search (they are not re-rounded against the stored fp16 scale). Q4_0 / Q5_0: make_qx_quants
 * (8 / 16 levels a side); Q4_1 / Q5_1: make_qkx3 (-0.9, 0.05, 36 steps). -> the law integers, and the codes in L. */
EXPORT int gq_rowsig(const float *ref, int64_t nrows, int64_t ne0, uint64_t fz, float *out) {
    for (int64_t r = 0; r < nrows; r++) {
        const float *x = ref + r * ne0; float sum_x2 = 0.0f;
        for (int64_t j = 0; j < ne0; j++) sum_x2 = FA(0, x[j], x[j], sum_x2);
        out[r] = sum_x2 / (float)ne0;
    }
    return 0;
}

static int w32_search(int t, const float *xb, const float *qw, float sigma2, uint64_t fz, uint16_t *v, int16_t *L) {
    float w[32], d, mn; int Li[32], j; uint8_t Lu[32];
    for (j = 0; j < 32; j++) w[j] = (qw ? qw[j] : 1.0f) * sqrtf(FA(1, xb[j], xb[j], sigma2));
    switch (t) {
    case T_Q4_0: case T_Q5_0:
        d = z_qx(fz, 32, t == T_Q4_0 ? 8 : 16, xb, w, Li, 0); v[0] = f2h(d);
        for (j = 0; j < 32; j++) L[j] = (int16_t)Li[j];
        return 0;
    case T_Q4_1: case T_Q5_1:
        d = z_qkx2(fz, 32, t == T_Q4_1 ? 15 : 31, xb, w, &mn, -0.9f, 0.05f, 36, 0, Lu); v[0] = f2h(d); v[1] = f2h(-mn);
        for (j = 0; j < 32; j++) L[j] = (int16_t)Lu[j];
        return 0;
    default: return -1;
    }
}

/* the law of each block; sig: sigma2 of the row each block lies in */
EXPORT int gq_lawpred_w32(int t, const float *ref, int64_t nblk, const float *qw, const float *sig, uint64_t fz, uint16_t *out) {
    int nl = nlaw(t); int16_t L[32];
    if (t != T_Q4_0 && t != T_Q5_0 && t != T_Q4_1 && t != T_Q5_1) return -1;
    for (int64_t i = 0; i < nblk; i++) if (w32_search(t, ref + i * 32, qw ? qw + i * 32 : 0, sig[i], fz, out + i * nl, L)) return -1;
    return 0;
}

/* codes: where the search reproduces the block's stored law, its own integers are the prediction; elsewhere `predict` */
static void w32_predict(int t, const uint8_t *b, const float *ref, const float *qw, float sig, uint64_t fz, int16_t *p) {
    uint16_t v[2] = {0, 0}, a[2] = {0, 0}; int16_t L[32]; int nl = nlaw(t), hi = (t == T_Q4_0 || t == T_Q4_1) ? 15 : 31, j;
    w32_search(t, ref, qw, sig, fz, v, L); law_get(t, b, a);
    if (v[0] == a[0] && (nl < 2 || v[1] == a[1])) { for (j = 0; j < 32; j++) p[j] = (int16_t)(L[j] < 0 ? 0 : (L[j] > hi ? hi : L[j])); return; }
    predict(t, b, ref, p);
}

EXPORT int64_t gq_encode_w32(int t, const uint8_t *blocks, int64_t nblk, const float *ref, const float *qw, const float *sig, uint64_t fz, int16_t *res) {
    int bs, wpb, nc, lo, hi; int16_t q[32], p[32]; int64_t zeros = 0;
    if ((t != T_Q4_0 && t != T_Q5_0 && t != T_Q4_1 && t != T_Q5_1) || tinfo(t, &bs, &wpb, &nc, &lo, &hi)) return -1;
    for (int64_t i = 0; i < nblk; i++) {
        get_codes(t, blocks + i * bs, q); w32_predict(t, blocks + i * bs, ref + i * 32, qw ? qw + i * 32 : 0, sig[i], fz, p);
        for (int k = 0; k < 32; k++) { int16_t r = (int16_t)(q[k] - p[k]); res[i * 32 + k] = r; zeros += (r == 0); }
    }
    return zeros;
}

EXPORT int gq_decode_w32(int t, uint8_t *blocks, int64_t nblk, const float *ref, const float *qw, const float *sig, uint64_t fz, const int16_t *res) {
    int bs, wpb, nc, lo, hi; int16_t q[32], p[32];
    if ((t != T_Q4_0 && t != T_Q5_0 && t != T_Q4_1 && t != T_Q5_1) || tinfo(t, &bs, &wpb, &nc, &lo, &hi)) return -1;
    for (int64_t i = 0; i < nblk; i++) {
        w32_predict(t, blocks + i * bs, ref + i * 32, qw ? qw + i * 32 : 0, sig[i], fz, p);
        for (int k = 0; k < 32; k++) q[k] = (int16_t)(p[k] + res[i * 32 + k]);
        put_codes(t, q, blocks + i * bs);
    }
    return 0;
}

/* The plain search (no importance matrix) as a build with fused products computes it: the same routines, the same
 * sites, plus 33 the sum of x^2 of a Q4_K / Q5_K sub-block, 34 / 35 nearest_int of a scale / a min against the block
 * maximum. Measured on a static file (mradermacher/Qwen2.5-Coder-0.5B-Instruct-GGUF against its f16): without the
 * fused products the whole law of a block is right for 93.4 % (Q4_K), 69.6 % (Q5_K), 99.8 % (Q6_K) of the blocks.
 * -1: this type has no fused form here (the caller uses the plain search). */
static int law_pred_fz(int t, const float *x, uint64_t fz, uint16_t *v, float *sm) {
    float *scales = sm, *mins = sm + 16;
    int i, j;
    for (i = 0; i < 32; i++) sm[i] = 0.0f;
    switch (t) {
    case T_IQ4_NL: case T_IQ4_XS: iq4_law(t, x, 0, 0, fz, v, sm); return 0;
    case T_Q4_K: case T_Q5_K: {
        int nmax = (t == T_Q4_K) ? 15 : 31, nstep = (t == T_Q4_K) ? 20 : 15;
        float rmin = (t == T_Q4_K) ? -1.0f : -0.5f, w[32], max_scale = 0.0f, max_min = 0.0f, inv_scale, inv_min;
        for (j = 0; j < 8; j++) {
            float sum_x2 = 0.0f, av_x;
            for (i = 0; i < 32; i++) sum_x2 = FA(33, x[32 * j + i], x[32 * j + i], sum_x2);
            av_x = sqrtf(sum_x2 / 32.0f);
            for (i = 0; i < 32; i++) w[i] = av_x + fabsf(x[32 * j + i]);
            scales[j] = z_qkx(fz, 32, nmax, x + 32 * j, w, &mins[j], rmin, 0.1f, nstep, 0);
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j] > max_min) max_min = mins[j];
        }
        inv_scale = max_scale > 0.0f ? 63.0f / max_scale : 0.0f; inv_min = max_min > 0.0f ? 63.0f / max_min : 0.0f;
        v[0] = f2h(max_scale / 63.0f); v[1] = f2h(max_min / 63.0f);
        for (j = 0; j < 8; j++) {
            int a = zni(fz, 34, inv_scale, scales[j]), b2 = zni(fz, 35, inv_min, mins[j]);
            v[2 + j] = (uint16_t)(a > 63 ? 63 : (a < 0 ? 0 : a)); v[10 + j] = (uint16_t)(b2 > 63 ? 63 : (b2 < 0 ? 0 : b2));
        }
    } return 0;
    case T_Q6_K: {
        float max_scale = 0.0f, max_abs = 0.0f, iscale;
        for (j = 0; j < 16; j++) {
            float s2 = z_qx(fz, 16, 32, x + 16 * j, 0, 0, 1), a = fabsf(s2);
            scales[j] = s2;
            if (a > max_abs) { max_abs = a; max_scale = s2; }
        }
        if (max_abs < 1e-15f) { v[0] = 0; for (j = 0; j < 16; j++) v[1 + j] = 128; return 0; }
        iscale = -128.0f / max_scale;
        v[0] = f2h(1.0f / iscale);
        for (j = 0; j < 16; j++) {
            int l = zni(fz, 58, iscale, scales[j]);
            if (l > 127) l = 127;
            if (l < -128) l = -128;
            v[1 + j] = (uint16_t)(l + 128);
        }
    } return 0;
    case T_Q2_K: {
        float w[16], max_scale = 0.0f, max_min = 0.0f;
        for (j = 0; j < 16; j++) {
            for (i = 0; i < 16; i++) w[i] = fabsf(x[16 * j + i]);
            scales[j] = z_qkx(fz, 16, 3, x + 16 * j, w, &mins[j], -0.5f, 0.1f, 15, 1);
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j] > max_min) max_min = mins[j];
        }
        v[0] = f2h(max_scale > 0.0f ? max_scale / 15.0f : 0.0f);
        v[1] = f2h(max_min > 0.0f ? max_min / 15.0f : 0.0f);
        for (j = 0; j < 16; j++) {
            int a = max_scale > 0.0f ? zni(fz, 34, 15.0f / max_scale, scales[j]) : 0;
            int b2 = max_min > 0.0f ? zni(fz, 35, 15.0f / max_min, mins[j]) : 0;
            v[2 + j] = (uint16_t)(a > 15 ? 15 : (a < 0 ? 0 : a));
            v[18 + j] = (uint16_t)(b2 > 15 ? 15 : (b2 < 0 ? 0 : b2));
        }
    } return 0;
    default: return -1;
    }
}

EXPORT int gq_lawpred_fz(int t, const float *ref, int64_t nblk, uint64_t fz, uint16_t *out, float *sm) {
    int bs, wpb, nc, lo, hi, nl = nlaw(t); int64_t i;
    if (tinfo(t, &bs, &wpb, &nc, &lo, &hi) || !nl) return -1;
    for (i = 0; i < nblk; i++) if (law_pred_fz(t, ref + i * wpb, fz, out + i * nl, sm + i * 32)) return -1;
    return 0;
}

/* fz: which products a build of ggml with contraction fused (the sites above); 0 = none */
EXPORT int gq_lawpred_w(int t, const float *ref, int64_t nblk, const float *qw, uint64_t fz, uint16_t *out, float *sm) {
    int bs, wpb, nc, lo, hi, nl = nlaw(t); int64_t i;
    if (tinfo(t, &bs, &wpb, &nc, &lo, &hi) || !nl) return -1;
    for (i = 0; i < nblk; i++) if (law_pred_w(t, ref + i * wpb, qw ? qw + i * wpb : 0, fz, out + i * nl, sm + i * 32)) return -1;
    return 0;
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
    case T_Q6_K: case T_Q3_K: case T_IQ4_XS: return 1;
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

/* ================= exact re-quantisation of the codebook types =========================================================
 * ggml's quantize_row_iq2_xxs_impl / iq2_xs_impl / iq2_s_impl / iq3_xxs_impl / iq3_s_impl (ggml-quants.c), one routine
 * with the differences of the five as parameters. Given the float tensor, the importance weights (or none, for the
 * types ggml quantises without) and the build's fused products, it gives the block bytes the quantiser wrote.
 * Every block is computed from its own 256 weights alone (no state passes from block to block), so the result does
 * not depend on how the work is split among threads.
 *   fz   the shared sites (0: sum x^2, 1: sigma2 + x^2, 19-32: make_qp_quants)
 *   gz   the sites of these routines: 0 is*step + c, 1-2 rounding in the scale loop, 3-4 neighbour distance,
 *        5-6 sums in the loop, 7-8 rounding of the last pass, 9-10 its sums, 11-12 rounding of the sub-block scales,
 *        13-14 the no-matrix weight of IQ2_S (x*x fused / 0.25*sigma2 fused)
 * make_qp_quants keeps its levels in unsigned bytes while one weight of a group can be negative after the parity
 * flip: a level of -1 is read back as 255 there. z_qp8 does the same (0.2 % of IQ2_XXS blocks depend on it). */
typedef struct { int t, gw, ng, sb, kmax, par, s2, mode, isn, nwant; float step, eps, fudge; int bits; int8_t *g; int *map; uint16_t *nb; int8_t *nq; uint32_t *qpos; int nmax; } cbx;
static cbx CX[] = {       /* mode 0: last pass over every group when scale > 0; 1: only groups off the grid; 2: every group when any is off */
    {T_IQ2_XXS, 8, 256, 32, 3, 1, 1, 0, 6, 2, 0.1f, 1e-15f, 1.0f, 2, 0, 0, 0},
    {T_IQ2_XS, 8, 512, 16, 3, 1, 1, 1, 9, 2, 0.1f, 1e-15f, 1.0f, 2, 0, 0, 0},
    {T_IQ2_S, 8, 1024, 16, 3, 0, 2, 1, 9, 1, 0.1f, 1e-8f, 0.9875f, 2, 0, 0, 0},
    {T_IQ3_XXS, 4, 256, 32, 8, 1, 2, 1, 15, 2, 0.2f, 1e-8f, 1.0125f, 3, 0, 0, 0},
    {T_IQ3_S, 4, 512, 32, 8, 0, 2, 2, 9, 3, 0.2f, 0.0f, 1.033f, 3, 0, 0, 0},
    {T_IQ1_S, 8, 2048, 32, 3, 0, 2, 9, 0, 3, 0.0f, 1e-12f, 1.125f, 2, 0, 0, 0},       /* mode 9: the routines of cx1_block; only the tables are shared */
    {T_IQ1_M, 8, 2048, 16, 3, 0, 2, 9, 0, 3, 0.0f, 1e-7f, 1.1125f, 2, 0, 0, 0},
};
static cbx *cx_of(int t) {
    if (t == T_IQ3_S_R) t = T_IQ3_S;
    for (size_t i = 0; i < sizeof CX / sizeof CX[0]; i++) if (CX[i].t == t) return &CX[i];
    return 0;
}
static int cx_prepare(cbx *c) {                      /* the quantiser's tables: levels of every row, lattice point -> row or neighbour list */
    cbk *k = cb_of(c->t == T_IQ3_S ? T_IQ3_S_R : c->t); int gw = c->gw, ng = c->ng, bits = c->bits, ms = 1 << (bits * gw), lm = (1 << bits) - 1;
    int8_t *g; int *map, *dist; uint16_t *nb = 0; size_t cap = 0, cnt = 0;
    if (c->map) return 0;
    if (!k) return -1;
    g = (int8_t *)malloc((size_t)ng * gw); map = (int *)malloc((size_t)ms * sizeof(int)); dist = (int *)malloc((size_t)ng * sizeof(int));
    if (!g || !map || !dist) { free(g); free(map); free(dist); return -1; }
    for (int r = 0; r < ng; r++) for (int i = 0; i < gw; i++) {
        int v = k->grid[r * gw + i], l = 0;
        for (int j = 0; j < k->nlev; j++) if ((int)k->lev[j] == v) l = j;
        g[r * gw + i] = (int8_t)(2 * l + 1);
    }
    for (int i = 0; i < ms; i++) map[i] = -1;
    for (int r = 0; r < ng; r++) { int idx = 0; for (int i = 0; i < gw; i++) idx |= ((g[r * gw + i] - 1) / 2) << (bits * i); map[idx] = r; }
    for (int p = 0; p < ms; p++) {
        int pos[8], ok = 1, dprev = -1; size_t start;
        if (map[p] >= 0) continue;
        for (int i = 0; i < gw; i++) { int l = (p >> (bits * i)) & lm; if (l >= c->kmax) ok = 0; pos[i] = 2 * l + 1; }
        if (!ok) continue;                           /* a level the quantiser never rounds to: the point is never asked for */
        for (int r = 0; r < ng; r++) { int d = 0; for (int i = 0; i < gw; i++) { int e = g[r * gw + i] - pos[i]; d += e * e; } dist[r] = d; }
        if (cnt + (size_t)ng + 1 > cap) { size_t nc = cap ? 2 * cap : ((size_t)1 << 16); uint16_t *q; while (nc < cnt + (size_t)ng + 1) nc *= 2; q = (uint16_t *)realloc(nb, nc * sizeof(uint16_t)); if (!q) { free(nb); free(g); free(map); free(dist); return -1; } nb = q; cap = nc; }
        start = cnt++;
        for (int ring = 0; ring < c->nwant; ring++) {    /* rows in order of (distance, index), the first nwant distinct distances */
            int dmin = -1;
            for (int r = 0; r < ng; r++) if (dist[r] > dprev && (dmin < 0 || dist[r] < dmin)) dmin = dist[r];
            if (dmin < 0) break;
            for (int r = 0; r < ng; r++) if (dist[r] == dmin) nb[cnt++] = (uint16_t)r;
            dprev = dmin;
        }
        nb[start] = (uint16_t)(cnt - start - 1); map[p] = -(int)(start + 1);
    }
    {                                                /* the neighbours' levels once more, one weight position after another, for cx_best */
        size_t tot = 0, a = 0, at = 0; int8_t *nq; uint32_t *qpos;
        while (a < cnt) { tot += (size_t)nb[a] * gw; if (nb[a] > c->nmax) c->nmax = nb[a]; a += (size_t)nb[a] + 1; }
        nq = (int8_t *)malloc(tot + 1); qpos = (uint32_t *)malloc((cnt + 1) * sizeof(uint32_t));
        if (!nq || !qpos || tot > 0xffffffffu) { free(nq); free(qpos); free(nb); free(g); free(map); free(dist); return -1; }
        for (a = 0; a < cnt; a += (size_t)nb[a] + 1) {
            int n = nb[a]; qpos[a] = (uint32_t)at;
            for (int i = 0; i < gw; i++) for (int j = 0; j < n; j++) nq[at++] = g[(size_t)nb[a + 1 + j] * gw + i];
        }
        c->nq = nq; c->qpos = qpos;
    }
    free(dist); c->g = g; c->nb = nb; c->map = map;
    return 0;
}
EXPORT int gq_cbx_prepare(int t) { cbx *c = cx_of(t); return (t == T_IQ4_NL || t == T_IQ4_XS) ? 0 : c ? cx_prepare(c) : -1; }     /* call once for a type before any threads use it */

static float z_qp8(uint64_t fz, int n, int nmax, const float *x, const float *w) {     /* make_qp_quants with its unsigned-byte levels */
    float max = 0.0f, iscale, scale, best_mse = 0.0f, sumlx = 0.0f, suml2 = 0.0f; uint8_t L[32];
    int i, is, itry;
    for (i = 0; i < n; i++) if (x[i] > max) max = x[i];
    if (!(max != 0.0f)) return 0.0f;
    iscale = (float)nmax / max;
    for (i = 0; i < n; i++) L[i] = (uint8_t)zni(fz, 19, iscale, x[i]);
    scale = 1.0f / iscale;
    for (i = 0; i < n; i++) { float diff = FS(20, scale, (float)L[i], x[i]); best_mse = FA(21, w[i] * diff, diff, best_mse); }
    for (is = -4; is <= 4; is++) {
        float iscale_is, scale_is, mse = 0.0f;
        if (is == 0) continue;
        iscale_is = FA(22, 0.1f, (float)is, (float)nmax) / max; scale_is = 1.0f / iscale_is;
        for (i = 0; i < n; i++) {
            int l = zni(fz, 23, iscale_is, x[i]); float diff;
            if (l > nmax) l = nmax;
            diff = FS(24, scale_is, (float)l, x[i]); mse = FA(25, w[i] * diff, diff, mse);
        }
        if (mse < best_mse) { best_mse = mse; iscale = iscale_is; }
    }
    for (i = 0; i < n; i++) {
        int l = zni(fz, 26, iscale, x[i]);
        if (l > nmax) l = nmax;
        L[i] = (uint8_t)l; sumlx = FA(27, w[i] * x[i], (float)l, sumlx); suml2 = FA(28, w[i] * (float)l, (float)l, suml2);
    }
    for (itry = 0; itry < 5; itry++) {
        int n_changed = 0;
        for (i = 0; i < n; i++) {
            float slx = FS(29, w[i] * x[i], (float)L[i], sumlx), sl2 = FS(30, w[i] * (float)L[i], (float)L[i], suml2);
            if (slx > 0.0f && sl2 > 0.0f) {
                int new_l = near_int(x[i] * sl2 / slx);
                if (new_l > nmax) new_l = nmax;
                if (new_l != (int)L[i]) {
                    slx = FA(31, w[i] * x[i], (float)new_l, slx); sl2 = FA(32, w[i] * (float)new_l, (float)new_l, sl2);
                    if (slx * slx * suml2 > sumlx * sumlx * sl2) { L[i] = (uint8_t)new_l; sumlx = slx; suml2 = sl2; n_changed++; }
                }
            }
        }
        if (!n_changed) break;
    }
    return sumlx / suml2;
}
#define GB(k) ((gz >> (k)) & 1)
#define GA(k, a, b, c) (GB(k) ? __builtin_fmaf((a), (b), (c)) : (a) * (b) + (c))
static int cx_ni(uint64_t gz, int k1, float id, float xv) {      /* nearest_int(0.5f * (id * xv - 1)) */
    float t = GB(k1) ? __builtin_fmaf(id, xv, -1.0f) : id * xv - 1.0f, val = GB(k1 + 1) ? __builtin_fmaf(0.5f, t, 12582912.0f) : 0.5f * t + 12582912.0f; int32_t i;
    memcpy(&i, &val, 4); return (int)((i & 0x007fffff) - 0x00400000);
}
typedef struct { int start[8], nmax, hmode; int8_t *hint; double *Q, *P, *sc; } cxs;      /* hmode 1: record the winning candidate of each sub-block in hint, 2: evaluate only that one */      /* scratch of one call: per group, the lattice point whose coefficients are held */
static float cx_d2(const cbx *c, uint64_t gz, int row, const float *xval, const float *w, float scale) {      /* one neighbour's distance, as ggml adds it up */
    const int8_t *pg = c->g + (size_t)row * c->gw; float d2 = 0.0f;
    for (int i = 0; i < c->gw; i++) { float q = (float)pg[i], diff = GB(3) ? __builtin_fmaf(scale, q, -xval[i]) : scale * q - xval[i]; d2 = GA(4, w[i] * diff, diff, d2); }
    return d2;
}
/* iq2/iq3_find_best_neighbour: the neighbour of smallest d2 = sum w (scale q - x)^2 in float, the first one on a tie.
 * Fast path: d2 = scale^2 Q - 2 scale P + const with Q = sum w q^2 and P = sum w q x, which do not depend on the scale;
 * they are kept (in double) for the group's current lattice point, so a new scale costs one multiply-add a neighbour.
 * The float d2 of the routine differs from the exact one by at most 2^-20 S, S = sum w (scale qmax + |x|)^2 (three
 * rounded operations a term on numbers no larger than S). Neighbours more than 2^-14 S above the smallest exact value
 * can therefore neither win nor tie in float; if one neighbour is left it is the answer, otherwise the float search
 * runs among those left, in list order. Outside the range where that bound holds the plain search runs. */
static void cx_best(const cbx *c, uint64_t gz, int start, const float *xval, const float *w, float scale, int8_t *L, cxs *sx, int k) {
    const uint16_t *nb = c->nb + start; const int8_t *q8 = c->nq + c->qpos[start]; int n = nb[0], gi = nb[1], gw = c->gw, done = 0;
    if (sx && !GB(62)) {
        double *Q = sx->Q + (size_t)k * sx->nmax, *P = sx->P + (size_t)k * sx->nmax, *sc = sx->sc, s = (double)scale, qm = (double)(2 * c->kmax - 1), S = 0.0;
        for (int i = 0; i < gw; i++) { double a = s * qm + fabs((double)xval[i]); S += fabs((double)w[i]) * a * a; }
        if (s > 1e-30 && s < 1e30 && S > 1e-18 && S < 1e30) {
            double m = 1.7e308; int cnt = 0, jm = 0;
            if (sx->start[k] != start) {
                for (int j = 0; j < n; j++) { Q[j] = 0.0; P[j] = 0.0; }
                for (int i = 0; i < gw; i++) {
                    const int8_t *qi = q8 + (size_t)i * n; double wi = (double)w[i], wx = wi * (double)xval[i];
                    for (int j = 0; j < n; j++) { double q = (double)qi[j]; Q[j] += wi * q * q; P[j] += wx * q; }
                }
                sx->start[k] = start;
            }
            for (int j = 0; j < n; j++) { double a = s * (s * Q[j] - 2.0 * P[j]); sc[j] = a; if (a < m) { m = a; jm = j; } }
            m += S * 0x1p-14;
            for (int j = 0; j < n; j++) cnt += sc[j] <= m;
            if (cnt == 1) gi = nb[jm + 1];
            else {
                float best = 3.402823466e38f;
                for (int j = 0; j < n; j++) if (sc[j] <= m) { float d2 = cx_d2(c, gz, nb[j + 1], xval, w, scale); if (d2 < best) { best = d2; gi = nb[j + 1]; } }
            }
            done = 1;
        }
    }
    if (!done) {
        int f3 = (int)GB(3), f4 = (int)GB(4); float d2[1024], best = 3.402823466e38f;   /* a list is never longer than the codebook (1024 rows at most) */
        for (int j = 0; j < n; j++) d2[j] = 0.0f;
        for (int i = 0; i < gw; i++) {               /* for every neighbour: d2 += w[i] * diff * diff, i = 0, 1, ... as ggml adds them */
            const int8_t *qi = q8 + (size_t)i * n; float xi = xval[i], wi = w[i];
            if (f3 && f4) for (int j = 0; j < n; j++) { float diff = __builtin_fmaf(scale, (float)qi[j], -xi); d2[j] = __builtin_fmaf(wi * diff, diff, d2[j]); }
            else if (f3) for (int j = 0; j < n; j++) { float diff = __builtin_fmaf(scale, (float)qi[j], -xi); d2[j] = wi * diff * diff + d2[j]; }
            else if (f4) for (int j = 0; j < n; j++) { float diff = scale * (float)qi[j] - xi; d2[j] = __builtin_fmaf(wi * diff, diff, d2[j]); }
            else for (int j = 0; j < n; j++) { float diff = scale * (float)qi[j] - xi; d2[j] = wi * diff * diff + d2[j]; }
        }
        for (int j = 0; j < n; j++) if (d2[j] < best) { best = d2[j]; gi = nb[j + 1]; }
    }
    for (int i = 0; i < gw; i++) L[i] = (int8_t)((c->g[(size_t)gi * gw + i] - 1) / 2);
}
static void cx_round(uint64_t gz, int k1, float id, const float *xv, int n, int top, int8_t *L) {    /* clamp(nearest_int(0.5f * (id * x - 1)), 0, top), n weights */
    if (GB(k1) && GB(k1 + 1)) for (int i = 0; i < n; i++) {
        float v = __builtin_fmaf(0.5f, __builtin_fmaf(id, xv[i], -1.0f), 12582912.0f); int32_t b;
        memcpy(&b, &v, 4); b = (b & 0x007fffff) - 0x00400000; L[i] = (int8_t)(b < 0 ? 0 : (b > top ? top : b));
    }
    else for (int i = 0; i < n; i++) { int l = cx_ni(gz, k1, id, xv[i]); L[i] = (int8_t)(l < 0 ? 0 : (l > top ? top : l)); }
}
static void cx_block(const cbx *c, const float *xbl, const float *qwb, uint64_t fz, uint64_t gz, uint8_t *y, cxs *sx) {
    const int t = c->t, gw = c->gw, sb = c->sb, kmax = c->kmax, bits = c->bits, nsb = 256 / sb, ngr = sb / gw, nsg = sb / 8;
    float scales[16], weight[32], xval[32], waux[32], max_scale = 0.0f, sumx2 = 0.0f, sigma2; int8_t L[32], Laux[32], Lprev[32]; uint8_t bs[4], on[8], onaux[8], onprev[8], tmp[112];
    uint8_t *qsp, *sgp;                              /* IQ3_S: where the next sub-block's rows and signs go */
    memset(tmp, 0, sizeof tmp); memset(L, 0, sizeof L); memset(on, 0, sizeof on);
    qsp = tmp + 2; sgp = tmp + 74;
    for (int i = 0; i < 256; i++) sumx2 = FA(0, xbl[i], xbl[i], sumx2);
    sigma2 = c->s2 == 2 ? 2.0f * sumx2 / 256.0f : sumx2 / 256.0f;
    for (int ib = 0; ib < nsb; ib++) {
        const float *xb = xbl + sb * ib; float max, scale, den, best = 0.0f; int noff = 0, c0 = 2 * kmax - 1;
        if (sx) for (int k = 0; k < 8; k++) sx->start[k] = -1;       /* new weights: no coefficients held */
        if (qwb) { const float *qw = qwb + sb * ib; for (int i = 0; i < sb; i++) weight[i] = qw[i] * sqrtf(FA(1, xb[i], xb[i], sigma2)); }
        else if (t == T_IQ2_S) { float q4 = 0.25f * sigma2; for (int i = 0; i < sb; i++) weight[i] = GB(13) ? __builtin_fmaf(xb[i], xb[i], q4) : GB(14) ? __builtin_fmaf(0.25f, sigma2, xb[i] * xb[i]) : q4 + xb[i] * xb[i]; }
        else for (int i = 0; i < sb; i++) weight[i] = xb[i] * xb[i];
        for (int i = 0; i < sb; i++) waux[i] = sqrtf(weight[i]);
        for (int k = 0; k < nsg; k++) {
            int nflip = 0; uint8_t s = 0;
            for (int i = 0; i < 8; i++) { if (xb[8 * k + i] >= 0) xval[8 * k + i] = xb[8 * k + i]; else { xval[8 * k + i] = -xb[8 * k + i]; nflip++; s |= (uint8_t)(1 << i); } }
            if (c->par && (nflip & 1)) {
                int imin = 0; float min = weight[8 * k] * xb[8 * k] * xb[8 * k];
                for (int i = 1; i < 8; i++) { float ax = weight[8 * k + i] * xb[8 * k + i] * xb[8 * k + i]; if (ax < min) { min = ax; imin = i; } }
                xval[8 * k + imin] = -xval[8 * k + imin]; s ^= (uint8_t)(1 << imin);
            }
            bs[k] = c->par ? (uint8_t)(s & 127) : s;
        }
        max = xval[0]; for (int i = 1; i < sb; i++) if (xval[i] > max) max = xval[i];
        if (c->eps > 0.0f ? max < c->eps : !(max != 0.0f)) { scales[ib] = 0.0f; if (t != T_IQ2_S && t != T_IQ3_S) memset(L, 0, sizeof L); continue; }
        if (c->mode == 0) {
            scale = z_qp8(fz, sb, kmax + 1, xval, weight); den = scale * (float)kmax;
            if (!(den > 0.0f)) { scales[ib] = 0.0f; memset(L, 0, sizeof L); continue; }
        } else { scale = max / (float)c0; den = max; for (int k = 0; k < ngr; k++) on[k] = (uint8_t)(t != T_IQ3_S); }
        int wis = -99, is0 = -c->isn, is1 = c->isn;
        if (sx && sx->hmode == 2) { int hv = sx->hint[ib]; if (hv == -99) { is0 = 1; is1 = 0; } else is0 = is1 = hv; }
        for (int is = is0; is <= is1; is++) {
            float id = GA(0, (float)is, c->step, (float)c0) / den, this_scale = 1.0f / id, sumqx = 0.0f, sumq2 = 0.0f;
            cx_round(gz, 1, id, xval, sb, kmax - 1, Laux);
            for (int k = 0; k < ngr; k++) {
                int u = 0;
                for (int i = 0; i < gw; i++) u |= Laux[gw * k + i] << (bits * i);
                onaux[k] = 1;
                if (c->map[u] < 0) { onaux[k] = 0; cx_best(c, gz, -c->map[u] - 1, xval + gw * k, waux + gw * k, this_scale, Laux + gw * k, sx, k); }
            }
            if (is > is0 && !memcmp(Laux, Lprev, (size_t)sb) && !memcmp(onaux, onprev, (size_t)ngr)) continue;   /* the candidate of the step before, on and off the grid alike: same sums, same answer */
            memcpy(Lprev, Laux, (size_t)sb); memcpy(onprev, onaux, (size_t)ngr);
            for (int i = 0; i < sb; i++) { float w = weight[i], q = (float)(2 * Laux[i] + 1); sumqx = GA(5, w * xval[i], q, sumqx); sumq2 = GA(6, w * q, q, sumq2); }
            if (sumq2 > 0 && sumqx * sumqx > best * sumq2) { wis = is; scale = sumqx / sumq2; best = scale * sumqx; memcpy(L, Laux, (size_t)sb); memcpy(on, onaux, (size_t)ngr); }
        }
        if (sx && sx->hmode == 1) sx->hint[ib] = (int8_t)wis;
        for (int k = 0; k < ngr; k++) if (!on[k]) noff++;
        if (scale > 0 && (c->mode == 0 || noff > 0)) {
            float id = 1.0f / scale, sumqx = 0.0f, sumq2 = 0.0f;
            for (int k = 0; k < ngr; k++) {
                int u = 0; int8_t l8[8];
                if (c->mode == 1 && on[k]) continue;
                cx_round(gz, 7, id, xval + gw * k, gw, kmax - 1, l8);
                for (int i = 0; i < gw; i++) u |= l8[i] << (bits * i);
                if (c->map[u] < 0) cx_best(c, gz, -c->map[u] - 1, xval + gw * k, waux + gw * k, scale, L + gw * k, sx, k);
                else memcpy(L + gw * k, l8, (size_t)gw);
            }
            for (int i = 0; i < sb; i++) { float w = weight[i], q = (float)(2 * L[i] + 1); sumqx = GA(9, w * xval[i], q, sumqx); sumq2 = GA(10, w * q, q, sumq2); }
            if (sumq2 > 0) scale = sumqx / sumq2;
        }
        if (scale < 0) { scale = -scale; for (int k = 0; k < nsg; k++) bs[k] = c->par ? (uint8_t)((~bs[k]) & 127) : (uint8_t)~bs[k]; }
        for (int k = 0; k < ngr; k++) {
            int u = 0, gi;
            for (int i = 0; i < gw; i++) u |= L[gw * k + i] << (bits * i);
            gi = c->map[u]; if (gi < 0) gi = 0;
            switch (t) {
            case T_IQ2_XXS: tmp[2 + 8 * ib + k] = (uint8_t)gi; break;                                    /* q2[2 * ib] |= gi << 8 * k */
            case T_IQ2_XS: { unsigned v = (unsigned)gi | ((unsigned)bs[k] << 9); tmp[2 + 2 * (2 * ib + k)] = (uint8_t)v; tmp[3 + 2 * (2 * ib + k)] = (uint8_t)(v >> 8); } break;
            case T_IQ2_S: { int i8 = 2 * ib + k; tmp[2 + i8] = (uint8_t)gi; tmp[66 + i8 / 4] |= (uint8_t)((gi >> 8) << (2 * (i8 % 4))); tmp[2 + 32 + i8] = bs[k]; } break;
            case T_IQ3_XXS: tmp[2 + 8 * ib + k] = (uint8_t)gi; break;
            default: qsp[k] = (uint8_t)gi; tmp[66 + (ib * 8 + k) / 8] |= (uint8_t)((gi >> 8) << ((ib * 8 + k) % 8)); break;   /* IQ3_S */
            }
        }
        if (t == T_IQ2_XXS) wr32(tmp + 6 + 8 * ib, (uint32_t)bs[0] | ((uint32_t)bs[1] << 7) | ((uint32_t)bs[2] << 14) | ((uint32_t)bs[3] << 21));
        else if (t == T_IQ3_XXS) wr32(tmp + 66 + 4 * ib, (uint32_t)bs[0] | ((uint32_t)bs[1] << 7) | ((uint32_t)bs[2] << 14) | ((uint32_t)bs[3] << 21));
        else if (t == T_IQ3_S) { qsp += 8; for (int k = 0; k < 4; k++) sgp[k] = bs[k]; sgp += 4; }
        scales[ib] = scale; if (scale > max_scale) max_scale = scale;
    }
    if (!(max_scale != 0.0f)) {                       /* ggml clears the rows of these three; IQ2_S and IQ3_S keep what was written */
        if (t == T_IQ2_XXS || t == T_IQ2_XS) memset(tmp + 2, 0, 64);
        else if (t == T_IQ3_XXS) memset(tmp + 2, 0, 96);
    } else {
        float d = max_scale / 31.0f, id = 1.0f / d; uint16_t h = f2h(d * c->fudge);
        tmp[0] = (uint8_t)h; tmp[1] = (uint8_t)(h >> 8);
        for (int ib = 0; ib < nsb; ib++) {
            int l = cx_ni(gz, 11, id, scales[ib]); l = l < 0 ? 0 : (l > 15 ? 15 : l);
            switch (t) {
            case T_IQ2_XXS: tmp[2 + 8 * ib + 7] |= (uint8_t)(l << 4); break;
            case T_IQ2_XS: tmp[66 + ib / 2] |= (uint8_t)(l << (4 * (ib & 1))); break;
            case T_IQ2_S: tmp[74 + ib / 2] |= (uint8_t)(l << (4 * (ib & 1))); break;
            case T_IQ3_XXS: tmp[66 + 4 * ib + 3] |= (uint8_t)(l << 4); break;
            default: tmp[106 + ib / 2] |= (uint8_t)(l << (4 * (ib & 1))); break;
            }
        }
    }
    memcpy(y, tmp, (size_t)(t == T_IQ2_XXS ? 66 : t == T_IQ2_XS ? 74 : t == T_IQ2_S ? 82 : t == T_IQ3_XXS ? 98 : 110));
}
/* ---- IQ1_S and IQ1_M (quantize_row_iq1_s_impl, quantize_row_iq1_m_impl). A sub-block of 32 (16) weights is sorted; every
 * split of the sorted list into three runs (levels -1, 0, +1) is scored for the shift +1/8 and -1/8 (IQ1_M: for the four
 * combinations of a shift a half), the best split gives the levels; groups that are not codebook rows take a neighbour row;
 * the scale is refitted. gz sites of these routines: 16 the prefix sums, 17 / 18 the split's sum q x (17: the first
 * product fused into the second, the third into that; 18: the second into the first), 19 / 20 the same for sum q^2,
 * 21-22 the neighbour distance, 23-24 the refit sums, 25-26 the rounding of the sub-block scales, 27-28 the running
 * sums of IQ1_M, 29-30 its last refit. ggml sorts with qsort and compares the values only; equal values are kept in
 * their first order here (what glibc's merge sort does). */
static void cx1_sort(const float *xb, int n, int *idx) {             /* ascending, equal values in index order */
    for (int j = 0; j < n; j++) { int k = j; while (k > 0 && xb[idx[k - 1]] > xb[j]) { idx[k] = idx[k - 1]; k--; } idx[k] = j; }
}
static int cx1_best(const cbx *c, uint64_t gz, int start, const float *xb, const float *w, float scale, const float *xx, int8_t *L) {   /* iq1_find_best_neighbour2 */
    const uint16_t *nb = c->nb + start; int n = nb[0], gi = nb[1]; float best = 3.402823466e38f;
    for (int j = 1; j <= n; j++) {
        const int8_t *pg = c->g + (size_t)nb[j] * 8; float d2 = 0.0f;
        for (int i = 0; i < 8; i++) { float q = xx[(pg[i] - 1) / 2], diff = GB(21) ? __builtin_fmaf(scale, q, -xb[i]) : scale * q - xb[i]; d2 = GA(22, w[i] * diff, diff, d2); }
        if (d2 < best) { best = d2; gi = nb[j]; }
    }
    for (int i = 0; i < 8; i++) L[i] = (int8_t)((c->g[(size_t)gi * 8 + i] - 1) / 2);
    return gi;
}
static float cx1_e3(uint64_t gz, int k, float a, float x0, float b, float x1, float cc, float x2) {      /* a x0 + b x1 + cc x2, as the build adds it */
    if (GB(k)) return __builtin_fmaf(cc, x2, __builtin_fmaf(a, x0, b * x1));
    if (GB(k + 1)) return __builtin_fmaf(cc, x2, __builtin_fmaf(b, x1, a * x0));
    return a * x0 + b * x1 + cc * x2;
}
static void cx1_weights(const float *xb, const float *qw, int n, float sigma2, uint64_t fz, float *weight) {
    if (qw) for (int i = 0; i < n; i++) weight[i] = qw[i] * sqrtf(FA(1, xb[i], xb[i], sigma2));
    else for (int i = 0; i < n; i++) weight[i] = xb[i] * xb[i];
}
static void cx1_block(const cbx *c, const float *xbl, const float *qwb, uint64_t fz, uint64_t gz, uint8_t *y) {
    const int isS = c->t == T_IQ1_S, sb = c->sb, nsb = 256 / sb, ngr = sb / 8; const float D = 0.125f;
    const float x_p[3] = {-1.0f + D, D, 1.0f + D}, x_m[3] = {-1.0f - D, -D, 1.0f - D}; static const uint8_t masks[4] = {0x00, 0x80, 0x08, 0x88};
    float scales[16], weight[32], sumx[33], sumw[33], max_scale = 0.0f, sumx2 = 0.0f, sigma2; int8_t L[32]; int idx[32], shifts[16], index[4]; uint8_t tmp[56];
    uint8_t *qs = tmp + (isS ? 2 : 0), *qh = tmp + (isS ? 34 : 32);
    memset(tmp, 0, sizeof tmp); memset(shifts, 0, sizeof shifts);
    for (int i = 0; i < 256; i++) sumx2 = FA(0, xbl[i], xbl[i], sumx2);
    sigma2 = 2.0f * sumx2 / 256.0f;
    for (int ib = 0; ib < nsb; ib++) {
        const float *xb = xbl + sb * ib, *xx; float max, scale, best_score = -1.175494351e-38f; int bi1 = -1, bi2 = -1, bk = isS ? 0 : -1, all_on = 1;
        cx1_weights(xb, qwb ? qwb + sb * ib : 0, sb, sigma2, fz, weight);
        max = fabsf(xb[0]); for (int i = 1; i < sb; i++) { float a = fabsf(xb[i]); if (a > max) max = a; }
        if (max < c->eps) { scales[ib] = 0.0f; continue; }
        scale = max; cx1_sort(xb, sb, idx);
        if (isS) {
            sumx[0] = sumw[0] = 0.0f;
            for (int j = 0; j < sb; j++) { int i = idx[j]; sumx[j + 1] = GA(16, weight[i], xb[i], sumx[j]); sumw[j + 1] = sumw[j] + weight[i]; }
            for (int i1 = 0; i1 <= sb; i1++) for (int i2 = i1; i2 <= sb; i2++) {
                float a = sumx[i1] - sumx[0], b = sumx[i2] - sumx[i1], cc = sumx[sb] - sumx[i2], aw = sumw[i1] - sumw[0], bw = sumw[i2] - sumw[i1], cw = sumw[sb] - sumw[i2];
                for (int sh = 1; sh >= -1; sh -= 2) {
                    const float *xs = sh == 1 ? x_p : x_m;
                    float sumqx = cx1_e3(gz, 17, a, xs[0], b, xs[1], cc, xs[2]), sumq2 = cx1_e3(gz, 19, aw * xs[0], xs[0], bw * xs[1], xs[1], cw * xs[2], xs[2]);
                    if (sumq2 > 0 && sumqx * sumqx > best_score * sumq2) { scale = sumqx / sumq2; best_score = scale * sumqx; bi1 = i1; bi2 = i2; bk = sh; }
                }
            }
        } else {
            for (int i1 = 0; i1 <= sb; i1++) {
                float q1x[4] = {0, 0, 0, 0}, q12[4] = {0, 0, 0, 0}, q2x[4], q22[4];
                for (int j = 0; j < i1; j++) {       /* run 1, level -1: the same for every i2 */
                    int i = idx[j]; float w = weight[i];
                    for (int k = 0; k < 4; k++) { float xs = ((i < 8 ? k < 2 : (k & 1) == 0) ? x_p : x_m)[0]; q1x[k] = GA(27, w * xs, xb[i], q1x[k]); q12[k] = GA(28, w * xs, xs, q12[k]); }
                }
                memcpy(q2x, q1x, sizeof q2x); memcpy(q22, q12, sizeof q22);
                for (int i2 = i1; i2 <= sb; i2++) {
                    float sx[4], s2[4];
                    if (i2 > i1) {                   /* run 2 grows by one weight, level 0 */
                        int i = idx[i2 - 1]; float w = weight[i];
                        for (int k = 0; k < 4; k++) { float xs = ((i < 8 ? k < 2 : (k & 1) == 0) ? x_p : x_m)[1]; q2x[k] = GA(27, w * xs, xb[i], q2x[k]); q22[k] = GA(28, w * xs, xs, q22[k]); }
                    }
                    memcpy(sx, q2x, sizeof sx); memcpy(s2, q22, sizeof s2);
                    for (int j = i2; j < sb; j++) {  /* run 3, level +1 */
                        int i = idx[j]; float w = weight[i];
                        for (int k = 0; k < 4; k++) { float xs = ((i < 8 ? k < 2 : (k & 1) == 0) ? x_p : x_m)[2]; sx[k] = GA(27, w * xs, xb[i], sx[k]); s2[k] = GA(28, w * xs, xs, s2[k]); }
                    }
                    for (int k = 0; k < 4; k++) if (s2[k] > 0 && sx[k] * sx[k] > best_score * s2[k]) { scale = sx[k] / s2[k]; best_score = scale * sx[k]; bi1 = i1; bi2 = i2; bk = k; }
                }
            }
        }
        if (bi1 < 0) { scales[ib] = 0.0f; continue; }                /* no split scored above zero: ggml reads outside its buffer here */
        for (int j = 0; j < bi1; j++) L[idx[j]] = 0;
        for (int j = bi1; j < bi2; j++) L[idx[j]] = 1;
        for (int j = bi2; j < sb; j++) L[idx[j]] = 2;
        if (scale < 0) { for (int j = 0; j < sb; j++) L[j] = (int8_t)(2 - L[j]); scale = -scale; bk = isS ? -bk : 3 - bk; }
        for (int k = 0; k < ngr; k++) {
            int u = 0, gi;
            xx = isS ? (bk == 1 ? x_p : x_m) : ((k == 0 ? bk < 2 : (bk & 1) == 0) ? x_p : x_m);
            for (int j = 0; j < 8; j++) u |= L[8 * k + j] << (2 * j);
            gi = c->map[u];
            if (gi < 0) { all_on = 0; gi = cx1_best(c, gz, -gi - 1, xb + 8 * k, weight + 8 * k, scale, xx, L + 8 * k); }
            index[k] = gi;
        }
        if (!all_on) {
            float sumqx = 0.0f, sumq2 = 0.0f;
            for (int k = 0; k < ngr; k++) {
                const int8_t *pg = c->g + (size_t)index[k] * 8;
                xx = isS ? (bk == 1 ? x_p : x_m) : ((k == 0 ? bk < 2 : (bk & 1) == 0) ? x_p : x_m);
                for (int j = 0; j < 8; j++) { float w = weight[8 * k + j], q = xx[(pg[j] - 1) / 2]; sumqx = GA(23, w * q, xb[8 * k + j], sumqx); sumq2 = GA(24, w * q, q, sumq2); }
            }
            if (sumqx > 0 && sumq2 > 0) scale = sumqx / sumq2;
        }
        if (isS) {
            unsigned h = 0;
            for (int k = 0; k < 4; k++) { qs[4 * ib + k] = (uint8_t)index[k]; h |= (unsigned)(index[k] >> 8) << (3 * k); }
            qh[2 * ib] = (uint8_t)h; qh[2 * ib + 1] = (uint8_t)(h >> 8);
        } else { qs[2 * ib] = (uint8_t)index[0]; qs[2 * ib + 1] = (uint8_t)index[1]; qh[ib] = (uint8_t)((index[0] >> 8) | ((index[1] >> 8) << 4)); }
        scales[ib] = scale; shifts[ib] = bk; if (scale > max_scale) max_scale = scale;
    }
    if (max_scale != 0.0f) {
        float d = max_scale / 15.0f, id = 1.0f / d;
        if (isS) {
            uint16_t h = f2h(d * c->fudge);
            tmp[0] = (uint8_t)h; tmp[1] = (uint8_t)(h >> 8);
            for (int ib = 0; ib < 8; ib++) { int l = cx_ni(gz, 25, id, scales[ib]); l = l < 0 ? 0 : (l > 7 ? 7 : l); if (shifts[ib] == -1) l |= 8; qh[2 * ib + 1] |= (uint8_t)(l << 4); }
        } else {
            float sumqx = 0.0f, sumq2 = 0.0f; unsigned sc[4] = {0, 0, 0, 0}; uint16_t h;
            for (int ib = 0; ib < 16; ib++) {
                const float *xb = xbl + 16 * ib; int l = cx_ni(gz, 25, id, scales[ib]), sh = shifts[ib] < 0 ? 0 : shifts[ib]; l = l < 0 ? 0 : (l > 7 ? 7 : l);
                sc[ib / 4] |= (unsigned)l << (3 * (ib % 4)); qh[ib] |= masks[sh];
                cx1_weights(xb, qwb ? qwb + 16 * ib : 0, 16, sigma2, fz, weight);
                for (int k = 0; k < 2; k++) {
                    const float *xx = (k == 0 ? sh < 2 : (sh & 1) == 0) ? x_p : x_m; const int8_t *pg = c->g + (size_t)(qs[2 * ib + k] + ((qh[ib] << (8 - 4 * k)) & 0x700)) * 8;
                    for (int j = 0; j < 8; j++) { float w = weight[8 * k + j], q = xx[(pg[j] - 1) / 2] * (float)(2 * l + 1); sumqx = GA(29, w * q, xb[8 * k + j], sumqx); sumq2 = GA(30, w * q, q, sumq2); }
                }
            }
            if (sumq2 > 0) d = sumqx / sumq2;
            h = f2h(d * c->fudge);
            sc[0] |= (unsigned)(h & 0x000f) << 12; sc[1] |= (unsigned)(h & 0x00f0) << 8; sc[2] |= (unsigned)(h & 0x0f00) << 4; sc[3] |= (unsigned)(h & 0xf000);
            for (int i = 0; i < 4; i++) { tmp[48 + 2 * i] = (uint8_t)sc[i]; tmp[49 + 2 * i] = (uint8_t)(sc[i] >> 8); }
        }
    }
    memcpy(y, tmp, (size_t)(isS ? 50 : 56));
}
/* ---- IQ4_NL and IQ4_XS whole (quantize_row_iq4_nl_impl): the law of iq4_law, then every code as the quantiser rounds it -
 * the table value nearest to x / (d * l), with d the search's unrounded scale (the file keeps fp16(d)) and l the
 * sub-block's 6-bit multiplier (IQ4_NL: x / scale). */
static int iq4_bi(float x) {                         /* best_index_int8(16, kvalues_iq4nl, x) */
    int ml = 0, mu = 15;
    if (x <= KV4[0]) return 0;
    if (x >= KV4[15]) return 15;
    while (mu - ml > 1) { int mav = (ml + mu) / 2; if (x < KV4[mav]) mu = mav; else ml = mav; }
    return x - KV4[mu - 1] < KV4[mu] - x ? mu - 1 : mu;
}
static void iq4_block(int t, const float *x, const float *qw, uint64_t fz, uint8_t *y) {
    int nsb = (t == T_IQ4_NL) ? 1 : 8, ib, j; uint16_t v[9]; float sm[32]; uint8_t L[256], *qs = y + (nsb == 1 ? 2 : 8);
    iq4_law(t, x, qw, qw != 0, fz, v, sm);           /* sm: the unrounded scale of each 32-weight block */
    memset(y, 0, (size_t)(nsb == 1 ? 18 : 136));
    y[0] = (uint8_t)v[0]; y[1] = (uint8_t)(v[0] >> 8);
    if (nsb == 1) {
        float id = sm[0] != 0.0f ? 1.0f / sm[0] : 0.0f;
        for (j = 0; j < 32; j++) L[j] = (uint8_t)iq4_bi(id * x[j]);
    } else {
        float max_scale = 0.0f, amax = 0.0f, d, id; unsigned sh = 0;
        for (ib = 0; ib < 8; ib++) { float a = fabsf(sm[ib]); if (a > amax) { amax = a; max_scale = sm[ib]; } }
        d = -max_scale / 32.0f; id = d != 0.0f ? 1.0f / d : 0.0f;
        for (ib = 0; ib < 8; ib++) {
            int l = zni(fz, 61, id, sm[ib]); float dl, idl;
            l = l < -32 ? -32 : (l > 31 ? 31 : l);
            dl = d * (float)l; idl = dl != 0.0f ? 1.0f / dl : 0.0f;
            for (j = 0; j < 32; j++) L[32 * ib + j] = (uint8_t)iq4_bi(idl * x[32 * ib + j]);
            l += 32;
            y[4 + ib / 2] |= (uint8_t)((l & 15) << (4 * (ib & 1))); sh |= (unsigned)(l >> 4) << (2 * ib);
        }
        y[2] = (uint8_t)sh; y[3] = (uint8_t)(sh >> 8);
    }
    for (ib = 0; ib < nsb; ib++) for (j = 0; j < 16; j++) qs[16 * ib + j] = (uint8_t)(L[32 * ib + j] | (L[32 * ib + 16 + j] << 4));
}
/* -> 0, or -1 for a type this routine does not cover (or one ggml does not quantise without a matrix). qw NULL: no matrix */
EXPORT int gq_cbx_requant(int t, const float *ref, int64_t nblk, const float *qw, uint64_t fz, uint64_t gz, uint8_t *out) {
    cbx *c = cx_of(t); int bsz; cxs sx, *sp = 0; double *buf;
    if (t == T_IQ4_NL) { for (int64_t b = 0; b < nblk; b++) iq4_block(t, ref + b * 32, qw ? qw + b * 32 : 0, fz, out + b * 18); return 0; }      /* 32 weights a block */
    if (t == T_IQ4_XS) { for (int64_t b = 0; b < nblk; b++) iq4_block(t, ref + b * 256, qw ? qw + b * 256 : 0, fz, out + b * 136); return 0; }
    if (!c || !c->map) return -1;
    if (!qw && (c->t == T_IQ2_XXS || c->t == T_IQ2_XS || c->t == T_IQ1_S)) return -1;
    if (c->mode == 9) {
        bsz = c->t == T_IQ1_S ? 50 : 56;
        for (int64_t b = 0; b < nblk; b++) cx1_block(c, ref + b * 256, qw ? qw + b * 256 : 0, fz, gz, out + b * bsz);
        return 0;
    }
    bsz = c->t == T_IQ2_XXS ? 66 : c->t == T_IQ2_XS ? 74 : c->t == T_IQ2_S ? 82 : c->t == T_IQ3_XXS ? 98 : 110;
    buf = (double *)malloc((size_t)17 * (size_t)(c->nmax + 1) * sizeof(double));          /* without it the plain search runs: same bytes, slower */
    if (buf) { memset(&sx, 0, sizeof sx); sx.nmax = c->nmax + 1; sx.Q = buf; sx.P = buf + (size_t)8 * sx.nmax; sx.sc = buf + (size_t)16 * sx.nmax; sp = &sx; }
    for (int64_t b = 0; b < nblk; b++) cx_block(c, ref + b * 256, qw ? qw + b * 256 : 0, fz, gz, out + b * bsz, sp);
    free(buf);
    return 0;
}

/* gq_cbx_requant for the IQ2 / IQ3 types with a rebuild hint: one int8 a sub-block (nblk x 256 / sub-block weights), the
   scale candidate that won the search (-99: none). hmode 1 runs the whole search and records the hints; hmode 2
   evaluates only the recorded candidate. Same bytes when the hints come from hmode 1 on the same input and build
   (gguf_repo.pack checks it on every tensor before it stores them). */
EXPORT int gq_cbx_requant_h(int t, const float *ref, int64_t nblk, const float *qw, uint64_t fz, uint64_t gz, uint8_t *out, int8_t *hint, int hmode) {
    cbx *c = cx_of(t); int bsz, nsb; cxs sx; double *buf;
    if (!c || !c->map || c->mode == 9 || (hmode != 1 && hmode != 2)) return -1;
    if (c->t != T_IQ2_XXS && c->t != T_IQ2_XS && c->t != T_IQ2_S && c->t != T_IQ3_XXS && c->t != T_IQ3_S) return -1;
    bsz = c->t == T_IQ2_XXS ? 66 : c->t == T_IQ2_XS ? 74 : c->t == T_IQ2_S ? 82 : c->t == T_IQ3_XXS ? 98 : 110; nsb = 256 / c->sb;
    buf = (double *)malloc((size_t)17 * (size_t)(c->nmax + 1) * sizeof(double)); if (!buf) return -2;
    memset(&sx, 0, sizeof sx); sx.nmax = c->nmax + 1; sx.Q = buf; sx.P = buf + (size_t)8 * sx.nmax; sx.sc = buf + (size_t)16 * sx.nmax; sx.hmode = hmode;
    if (hmode == 1) memset(hint, -99, (size_t)nblk * (size_t)nsb);
    for (int64_t b = 0; b < nblk; b++) { sx.hint = hint + b * nsb; cx_block(c, ref + b * 256, qw ? qw + b * 256 : 0, fz, gz, out + b * bsz, &sx); }
    free(buf); return 0;
}
