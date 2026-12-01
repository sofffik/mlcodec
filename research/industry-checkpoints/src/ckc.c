/*
 * ckc: lab prototype, lossless coder for float tensors (checkpoints) given a PREDICTION of every value
 * (normally the previous checkpoint, or a function of it that the decoder can repeat).
 * Works on bit patterns only: ordered-integer view of the float, integer subtraction. Exactly reversible for every
 * bit pattern (signed zeros, NaN payloads, subnormals).
 * Range coder copied from dcx_core.h (LZMA style); probabilities here are 12-bit with two adaptation rates, and
 * several context models are mixed in the logistic domain (integer only, so encoder and decoder agree).
 *
 *   ckc <W> <target> <pred|-> <tensors.txt|-> <mode> <out> [X.u8|-] [S.u8|-]
 *     W        16 or 32 (bits per value, little endian)
 *     pred     same size as target ("-" = all zero bit patterns: single-file mode)
 *     tensors  text, one line per tensor: "<count> <rowlen>" (in file order). "-" = one tensor, rowlen = count
 *     mode     F = FM-Delta style (joint sign+bit-length, order 0, raw tail)        [baseline re-implementation]
 *              U = ULPack style  (zigzag, bit length | reference exponent, 2 refinement bits, raw tail) [baseline]
 *              or a number = sum of: 1 exponent-of-prediction context, 2 row/column scale context,
 *                 4 external context X, 8 sign-flip handling, 16 sign context from S, 32 two-pass exact-tensor flags
 *     X, S     optional byte per value, computed by the caller from data the decoder also has
 * The program encodes, writes the stream, decodes it again from the bytes and compares every value.
 * Build: zig cc -O2 -ffp-contract=off -o ckc.exe ckc.c
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---------------- growable byte buffer + range coder (from dcx_core.h) ---------------- */
typedef struct Buf { uint8_t *d; size_t n, cap; int err; } Buf;
static inline void put(Buf *b, uint8_t v)
{
    if (b->n == b->cap) {
        size_t nc = b->cap ? b->cap * 2 : 65536;
        uint8_t *nd = (uint8_t *)realloc(b->d, nc);
        if (!nd) { b->err = 1; return; }
        b->d = nd; b->cap = nc;
    }
    b->d[b->n++] = v;
}
typedef struct RC {
    uint64_t low; uint32_t range; uint8_t cache; uint64_t csize; Buf *out;
    uint32_t code; const uint8_t *p, *end;
} RC;
static inline void shift_low(RC *c)
{
    if ((uint32_t)c->low < 0xFF000000u || (c->low >> 32) != 0) {
        uint8_t carry = (uint8_t)(c->low >> 32), temp = c->cache;
        do { put(c->out, (uint8_t)(temp + carry)); temp = 0xFF; } while (--c->csize != 0);
        c->cache = (uint8_t)(c->low >> 24);
    }
    c->csize++;
    c->low = (c->low & 0x00FFFFFFu) << 8;
}
static inline void enc_init(RC *c, Buf *out) { memset(c, 0, sizeof(*c)); c->range = 0xFFFFFFFFu; c->csize = 1; c->out = out; }
static inline void enc_flush(RC *c) { int i; for (i = 0; i < 5; i++) shift_low(c); }
static inline uint8_t nextb(RC *c) { return c->p < c->end ? *c->p++ : 0; }
static inline void dec_init(RC *c, const uint8_t *b, size_t n)
{
    int i; memset(c, 0, sizeof(*c)); c->range = 0xFFFFFFFFu; c->p = b; c->end = b + n;
    for (i = 0; i < 5; i++) c->code = (c->code << 8) | nextb(c);
}
/* p1 = P(bit = 1) in 1/4096, 1..4095 */
static inline __attribute__((always_inline)) int rc_bit(RC *c, int p1, int bit, const int enc)
{
    uint32_t bound = (c->range >> 12) * (uint32_t)(4096 - p1);
    if (enc) {
        if (!bit) c->range = bound; else { c->low += bound; c->range -= bound; }
        while (c->range < (1u << 24)) { c->range <<= 8; shift_low(c); }
        return bit;
    }
    if (c->code < bound) { c->range = bound; bit = 0; } else { c->code -= bound; c->range -= bound; bit = 1; }
    while (c->range < (1u << 24)) { c->range <<= 8; c->code = (c->code << 8) | nextb(c); }
    return bit;
}

/* ---------------- raw tail bits (separate packed stream) ---------------- */
typedef struct BW { uint64_t acc; int nb; Buf *out; const uint8_t *p, *end; } BW;
static inline void bw_put(BW *w, uint64_t v, int n)   /* n <= 32 */
{
    w->acc |= v << w->nb; w->nb += n;
    while (w->nb >= 8) { put(w->out, (uint8_t)w->acc); w->acc >>= 8; w->nb -= 8; }
}
static inline void bw_flush(BW *w) { while (w->nb > 0) { put(w->out, (uint8_t)w->acc); w->acc >>= 8; w->nb -= 8; } w->nb = 0; }
static inline uint64_t bw_get(BW *w, int n)
{
    uint64_t v;
    while (w->nb < n) { w->acc |= (uint64_t)(w->p < w->end ? *w->p++ : 0) << w->nb; w->nb += 8; }
    v = n ? w->acc & (((uint64_t)1 << n) - 1) : 0; w->acc >>= n; w->nb -= n;
    return v;
}

/* ---------------- logistic mixing (integer, after lpaq1) ---------------- */
static int16_t STR[4096];
static inline int squash(int d)
{
    static const int t[33] = {1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101, 1546, 2047, 2549, 2994, 3348,
                              3607, 3785, 3901, 3975, 4024, 4050, 4068, 4079, 4085, 4089, 4092, 4093, 4094};
    int w;
    if (d > 2047) return 4095;
    if (d < -2047) return 1;
    w = d & 127; d = (d >> 7) + 16;
    return (t[d] * (128 - w) + t[d + 1] * w + 64) >> 7;
}
static void init_tables(void)
{
    int pi = 0, x, v, i;
    for (x = -2047; x <= 2047; x++) { v = squash(x); for (i = pi; i <= v; i++) STR[i] = (int16_t)x; pi = v + 1; }
    for (i = pi; i < 4096; i++) STR[i] = 2047;
}
typedef struct P2 { uint16_t f, s; } P2;       /* fast and slow estimates of P(1), 16-bit */
static inline int p12(const P2 *p) { int v = ((int)p->f + (int)p->s) >> 5; return v < 1 ? 1 : (v > 4095 ? 4095 : v); }
static inline void upd(P2 *p, int bit)
{
    if (bit) { p->f += (65535 - p->f) >> 4; p->s += (65535 - p->s) >> 7; }
    else { p->f -= p->f >> 4; p->s -= p->s >> 7; }
}
#define MAXK 6
/* code one binary decision with K models (pointers to their P2 cells) and one weight vector */
static inline __attribute__((always_inline)) int code_mix(RC *c, P2 **cell, int K, int32_t *w, int bit, const int enc)
{
    int st[MAXK], k, p, err;
    int64_t dot = 0;
    if (K == 1) {
        p = p12(cell[0]);
        bit = rc_bit(c, p, bit, enc);
        upd(cell[0], bit);
        return bit;
    }
    for (k = 0; k < K; k++) { st[k] = STR[p12(cell[k])]; dot += (int64_t)w[k] * st[k]; }
    p = squash((int)(dot >> 16));
    if (p < 1) p = 1;
    if (p > 4095) p = 4095;
    bit = rc_bit(c, p, bit, enc);
    err = ((bit << 12) - p);
    for (k = 0; k < K; k++) { w[k] += (st[k] * err) >> 10; upd(cell[k], bit); }
    return bit;
}

static inline int bitlen64(uint64_t v) { return v ? 64 - __builtin_clzll(v) : 0; }
static inline int imin(int a, int b) { return a < b ? a : b; }
static inline int imax(int a, int b) { return a > b ? a : b; }

typedef struct Cfg {
    int W; size_t N; int mode; char base;       /* base: 'F', 'U' or 0 (own model with `mode` flags) */
    const uint8_t *P, *X, *S;                   /* prediction bits (W/8 bytes per value), contexts */
    size_t nt; const size_t *tn, *tr;           /* tensors: count, row length */
} Cfg;

static inline uint32_t rd(const uint8_t *b, size_t i, int W) { if (W == 32) { uint32_t v; memcpy(&v, b + 4 * i, 4); return v; } else { uint16_t v; memcpy(&v, b + 2 * i, 2); return v; } }
static inline void wr(uint8_t *b, size_t i, int W, uint32_t u) { if (W == 32) memcpy(b + 4 * i, &u, 4); else { uint16_t v = (uint16_t)u; memcpy(b + 2 * i, &v, 2); } }
static inline int64_t ordv(uint32_t u, int W) { uint32_t sb = 1u << (W - 1); return (u & sb) ? -(int64_t)(u & (sb - 1)) - 1 : (int64_t)u; }
static inline uint32_t unordv(int64_t o, int W) { uint32_t sb = 1u << (W - 1); return o < 0 ? ((uint32_t)(-(o + 1)) | sb) : (uint32_t)o; }
static inline int efield(uint32_t u, int W) { return W == 32 ? (int)((u >> 23) & 0xFF) : (int)((u >> 10) & 0x1F); }

#define NQ 96
/* enc=1: T holds the target bits. enc=0: T is filled. */
static int run(const Cfg *g, uint8_t *T, Buf *out, Buf *tail, const uint8_t *in, size_t inlen, const uint8_t *tin, size_t tinlen, const int enc)
{
    const int W = g->W, mode = g->mode;
    const int fE = mode & 1, fN = (mode & 2) != 0, fX = (mode & 4) && g->X, fFlip = (mode & 8) != 0, fS = (mode & 16) && g->S, fTF = (mode & 32) != 0;
    /* model tables */
    P2 *tb0 = (P2 *)malloc(sizeof(P2) * 64 * 4);                 /* order 0 (x4: flip flag, 2-D flag) */
    P2 *tbE = (P2 *)malloc(sizeof(P2) * 64 * 512);               /* exponent (x2 flip) */
    P2 *tbQ = (P2 *)malloc(sizeof(P2) * 64 * NQ);                /* row+column scale */
    P2 *tbR = (P2 *)malloc(sizeof(P2) * 64 * NQ);                /* row scale only */
    P2 *tbX = (P2 *)malloc(sizeof(P2) * 64 * 256);               /* external */
    P2 *tbXE = (P2 *)malloc(sizeof(P2) * 64 * 256 * 64);         /* external x coarse exponent */
    P2 *tsg = (P2 *)malloc(sizeof(P2) * 2 * 64 * 4 * 8);         /* sign: sign(pred), b, hint, flip */
    P2 *tsgE = (P2 *)malloc(sizeof(P2) * 2 * 256 * 4);           /* sign: sign(pred), exponent, hint */
    P2 *tr1 = (P2 *)malloc(sizeof(P2) * 64 * 256 * 4);           /* refinement: b, exponent, prefix */
    P2 *tr1q = (P2 *)malloc(sizeof(P2) * 64 * NQ * 4);
    P2 *tfl = (P2 *)malloc(sizeof(P2) * 256), tfT[2];
    P2 *tfs = (P2 *)malloc(sizeof(P2) * 2 * 128);                /* F baseline: joint sign+bitlen tree */
    int32_t wb[64][MAXK], ws[4][MAXK], wr1[4][MAXK];
    int64_t *Cl = NULL; size_t clcap = 0;
    RC rc; BW bw;
    size_t ti, i0 = 0, i, k;
    int j;

    if (!tb0 || !tbE || !tbQ || !tbR || !tbX || !tbXE || !tsg || !tsgE || !tr1 || !tr1q || !tfl || !tfs) return -1;
#define INIT(t, n) for (k = 0; k < (size_t)(n); k++) { (t)[k].f = 32768; (t)[k].s = 32768; }
    INIT(tb0, 64 * 4) INIT(tbE, 64 * 512) INIT(tbQ, 64 * NQ) INIT(tbR, 64 * NQ) INIT(tbX, 64 * 256) INIT(tbXE, 64 * 256 * 64)
    INIT(tsg, 2 * 64 * 4 * 8) INIT(tsgE, 2 * 256 * 4) INIT(tr1, 64 * 256 * 4) INIT(tr1q, 64 * NQ * 4) INIT(tfl, 256) INIT(tfT, 2) INIT(tfs, 256)
    for (i = 0; i < 64; i++) for (j = 0; j < MAXK; j++) wb[i][j] = 22000;
    for (i = 0; i < 4; i++) for (j = 0; j < MAXK; j++) { ws[i][j] = 30000; wr1[i][j] = 30000; }
    memset(&bw, 0, sizeof(bw));
    if (enc) { enc_init(&rc, out); bw.out = tail; } else { dec_init(&rc, in, inlen); bw.p = tin; bw.end = tin + tinlen; }

    for (ti = 0; ti < g->nt; ti++) {
        const size_t n = g->tn[ti], R = g->tr[ti] ? g->tr[ti] : n;
        const int twoD = R < n;
        int64_t G = 0, Rw = 0;
        int same = 0;
        if (fTF) {                                   /* whole tensor identical to its prediction? */
            if (enc) { same = 1; for (i = 0; i < n && same; i++) same = rd(T, i0 + i, W) == rd(g->P, i0 + i, W); }
            same = rc_bit(&rc, p12(&tfT[0]), same, enc); upd(&tfT[0], same);
            if (same) { if (!enc) for (i = 0; i < n; i++) wr(T, i0 + i, W, rd(g->P, i0 + i, W)); i0 += n; continue; }
        }
        if (twoD && R > clcap) { Cl = (int64_t *)realloc(Cl, R * sizeof(int64_t)); clcap = R; if (!Cl) return -1; }
        for (i = 0; i < n; i++) {
            const size_t a = i0 + i, col = twoD ? i % R : i, row = twoD ? i / R : 0;
            uint32_t pu = g->P ? rd(g->P, a, W) : 0, xu = enc ? rd(T, a, W) : 0;
            const int E = efield(pu, W);
            int64_t d = 0, p; uint64_t ad = 0;
            int b = 0, neg = 0, flip = 0, La, r = 0;

            if (g->base == 'F') {                    /* ---- FM-Delta style ---- */
                int sym, node = 1, lv, bit;
                p = ordv(pu, W);
                if (enc) { d = ordv(xu, W) - p; ad = (uint64_t)(d < 0 ? -d : d); b = bitlen64(ad); sym = d < 0 ? 64 + b : b; } else sym = 0;
                for (lv = 6; lv >= 0; lv--) { bit = (sym >> lv) & 1; bit = rc_bit(&rc, p12(&tfs[node]), bit, enc); upd(&tfs[node], bit); node = node * 2 + bit; }
                if (!enc) { sym = node - 128; neg = sym >= 64; b = sym & 63; }
                if (b > 1) { if (enc) bw_put(&bw, ad & (((uint64_t)1 << (b - 1)) - 1), b - 1); else ad = bw_get(&bw, b - 1) | ((uint64_t)1 << (b - 1)); }
                else if (!enc) ad = (uint64_t)b;
                if (!enc) { d = neg ? -(int64_t)ad : (int64_t)ad; wr(T, a, W, unordv(p + d, W)); }
                continue;
            }
            if (g->base == 'U') {                    /* ---- ULPack style ---- */
                uint64_t z = 0; int node = 1, lv, bit, r1 = 0, r2 = 0;
                P2 *c1;
                p = ordv(pu, W);
                if (enc) { d = ordv(xu, W) - p; z = d < 0 ? ((uint64_t)(-d) << 1) - 1 : (uint64_t)d << 1; b = bitlen64(z); }
                for (lv = 5; lv >= 0; lv--) { c1 = &tbE[(size_t)E * 64 + node]; bit = (b >> lv) & 1; bit = rc_bit(&rc, p12(c1), bit, enc); upd(c1, bit); node = node * 2 + bit; }
                if (!enc) b = node - 64;
                if (b >= 2) { c1 = &tr1[((size_t)b * 256 + E) * 4]; r1 = enc ? (int)((z >> (b - 2)) & 1) : 0; r1 = rc_bit(&rc, p12(c1), r1, enc); upd(c1, r1); }
                if (b >= 3) { c1 = &tr1[((size_t)b * 256 + E) * 4 + 2 + r1]; r2 = enc ? (int)((z >> (b - 3)) & 1) : 0; r2 = rc_bit(&rc, p12(c1), r2, enc); upd(c1, r2); }
                if (b > 3) { if (enc) bw_put(&bw, z & (((uint64_t)1 << (b - 3)) - 1), b - 3); else z = bw_get(&bw, b - 3); }
                if (!enc) {
                    if (b >= 1) z |= (uint64_t)1 << (b - 1);
                    if (b >= 2) z |= (uint64_t)r1 << (b - 2);
                    if (b >= 3) z |= (uint64_t)r2 << (b - 3);
                    d = (z & 1) ? -(int64_t)((z + 1) >> 1) : (int64_t)(z >> 1);
                    wr(T, a, W, unordv(p + d, W));
                }
                continue;
            }
            /* ---- own model ---- */
            if (fFlip) {
                const uint32_t sb = 1u << (W - 1);
                flip = enc ? ((xu ^ pu) & sb) != 0 : 0;
                flip = rc_bit(&rc, p12(&tfl[E]), flip, enc); upd(&tfl[E], flip);
                if (flip) pu ^= sb;
            }
            p = ordv(pu, W);
            if (enc) { d = ordv(xu, W) - p; neg = d < 0; ad = (uint64_t)(neg ? -d : d); b = bitlen64(ad); }
            {
                P2 *cell[MAXK]; size_t cx[MAXK]; int K = 0, node = 1, lv, bit, q = 0, qr = 0;
                const int xc = fX ? g->X[a] : 0, sh = fS ? (g->S[a] & 3) : 0;
                P2 *tabs[MAXK];
                if (fN) {
                    int64_t Pq = twoD ? (i < R ? (col ? Rw : G) : (col ? Rw + Cl[col] - G : Cl[col])) : Rw;
                    q = (int)(Pq >> 4) - 4 * E + 8; q = imax(0, imin(NQ * 2 - 1, q)) >> 1;
                    Pq = col || !twoD ? Rw : G;
                    qr = (int)(Pq >> 4) - 4 * E + 8; qr = imax(0, imin(NQ * 2 - 1, qr)) >> 1;
                    if (i == 0) q = qr = 0;
                }
                if (!fE && !fN && !fX) { tabs[K] = tb0; cx[K++] = (size_t)(flip * 2 + twoD); }
                if (fE) { tabs[K] = tbE; cx[K++] = (size_t)(E + 256 * flip); }
                if (fN) { tabs[K] = tbQ; cx[K++] = (size_t)q; if (twoD) { tabs[K] = tbR; cx[K++] = (size_t)qr; } }
                if (fX) { tabs[K] = tbX; cx[K++] = (size_t)xc; tabs[K] = tbXE; cx[K++] = (size_t)xc * 64 + (size_t)imax(0, imin(63, W == 32 ? E - 86 : E)); }
                for (lv = 5; lv >= 0; lv--) {
                    for (j = 0; j < K; j++) cell[j] = &tabs[j][cx[j] * 64 + node];
                    bit = code_mix(&rc, cell, K, wb[node], (b >> lv) & 1, enc);
                    node = node * 2 + bit;
                }
                if (!enc) b = node - 64;
                if (b > 0) {                              /* sign */
                    const int sp = (int)(pu >> (W - 1)) & 1;
                    cell[0] = &tsg[(((size_t)sp * 64 + b) * 4 + sh) * 8 + flip];
                    cell[1] = &tsgE[((size_t)sp * 256 + E) * 4 + sh];
                    neg = code_mix(&rc, cell, 2, ws[sh], neg, enc);
                }
                if (b >= 2) {                             /* two refinement bits */
                    int r1, r2 = 0, nk = 1;
                    cell[0] = &tr1[((size_t)b * 256 + E) * 4];
                    if (fN) { cell[1] = &tr1q[((size_t)b * NQ + q) * 4]; nk = 2; }
                    r1 = code_mix(&rc, cell, nk, wr1[0], enc ? (int)((ad >> (b - 2)) & 1) : 0, enc);
                    if (b >= 3) {
                        cell[0] = &tr1[((size_t)b * 256 + E) * 4 + 2 + r1];
                        if (fN) cell[1] = &tr1q[((size_t)b * NQ + q) * 4 + 2 + r1];
                        r2 = code_mix(&rc, cell, nk, wr1[1 + r1], enc ? (int)((ad >> (b - 3)) & 1) : 0, enc);
                    }
                    r = r1 * 2 + r2;
                    if (b > 3) { if (enc) bw_put(&bw, ad & (((uint64_t)1 << (b - 3)) - 1), b - 3); else ad = bw_get(&bw, b - 3); }
                    if (!enc) {
                        if (b <= 3) ad = 0;
                        ad |= (uint64_t)1 << (b - 1); ad |= (uint64_t)r1 << (b - 2);
                        if (b >= 3) ad |= (uint64_t)r2 << (b - 3);
                    }
                } else if (!enc) ad = (uint64_t)b;
            }
            if (!enc) { d = neg ? -(int64_t)ad : (int64_t)ad; wr(T, a, W, unordv(p + d, W)); }
            if (fN) {                                 /* update scale trackers: quarter-octave log of |delta| in absolute units */
                La = (4 * (b + E) + r) << 4;
                if (i == 0) G = La; else G += (La - G) >> 6;
                if (col == 0 || !twoD) { if (i == 0 || twoD) Rw = La; else Rw += (La - Rw) >> 3; }
                else if (col == 1) Rw = (Rw + La) >> 1;
                else if (col < 4) Rw += (La - Rw) >> 1;
                else if (col < 8) Rw += (La - Rw) >> 2;
                else Rw += (La - Rw) >> 3;
                if (twoD) { if (row == 0) Cl[col] = La; else Cl[col] += (La - Cl[col]) >> 2; }
            }
        }
        i0 += n;
    }
    if (enc) { enc_flush(&rc); bw_flush(&bw); }
    free(tb0); free(tbE); free(tbQ); free(tbR); free(tbX); free(tbXE); free(tsg); free(tsgE); free(tr1); free(tr1q); free(tfl); free(tfs); free(Cl);
    return enc && (out->err || tail->err) ? -1 : 0;
}

static uint8_t *slurp(const char *fn, size_t *n)
{
    FILE *f = fopen(fn, "rb"); uint8_t *b; long long sz;
    if (!f) return NULL;
    _fseeki64(f, 0, SEEK_END); sz = _ftelli64(f); _fseeki64(f, 0, SEEK_SET);
    b = (uint8_t *)malloc((size_t)sz + 8);
    if (!b || fread(b, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); return NULL; }
    fclose(f); *n = (size_t)sz; return b;
}

int main(int argc, char **argv)
{
    Cfg g; uint8_t *T, *Y, *P = NULL, *X = NULL, *S = NULL; size_t nb, pn, xn, i, nt = 0, cap = 0, *tn = NULL, *tr = NULL, sum = 0;
    Buf out, tail; clock_t t0, t1, t2; FILE *f; double mb;
    if (argc < 7) { fprintf(stderr, "usage: ckc W target pred|- tensors|- mode out [X|-] [S|-]\n"); return 2; }
    memset(&g, 0, sizeof(g));
    g.W = atoi(argv[1]);
    if (g.W != 16 && g.W != 32) return 2;
    T = slurp(argv[2], &nb); if (!T) { fprintf(stderr, "cannot read target\n"); return 1; }
    g.N = nb / (g.W / 8);
    if (argv[3][0] != '-' || argv[3][1]) { P = slurp(argv[3], &pn); if (!P || pn != nb) { fprintf(stderr, "cannot read pred / size differs\n"); return 1; } }
    if (argv[4][0] != '-' || argv[4][1]) {
        unsigned long long a, b;
        f = fopen(argv[4], "r"); if (!f) { fprintf(stderr, "cannot read tensors\n"); return 1; }
        while (fscanf(f, "%llu %llu", &a, &b) == 2) {
            if (nt == cap) { cap = cap ? cap * 2 : 256; tn = (size_t *)realloc(tn, cap * sizeof(size_t)); tr = (size_t *)realloc(tr, cap * sizeof(size_t)); }
            tn[nt] = (size_t)a; tr[nt] = (size_t)b; sum += (size_t)a; nt++;
        }
        fclose(f);
        if (sum != g.N) { fprintf(stderr, "tensor table covers %zu of %zu values\n", sum, g.N); return 1; }
    } else { tn = (size_t *)malloc(sizeof(size_t)); tr = (size_t *)malloc(sizeof(size_t)); tn[0] = g.N; tr[0] = g.N; nt = 1; }
    g.nt = nt; g.tn = tn; g.tr = tr;
    if (argv[5][0] == 'F' || argv[5][0] == 'U') g.base = argv[5][0]; else g.mode = atoi(argv[5]);
    if (argc > 7 && (argv[7][0] != '-' || argv[7][1])) { X = slurp(argv[7], &xn); if (!X || xn != g.N) { fprintf(stderr, "cannot read X\n"); return 1; } }
    if (argc > 8 && (argv[8][0] != '-' || argv[8][1])) { S = slurp(argv[8], &xn); if (!S || xn != g.N) { fprintf(stderr, "cannot read S\n"); return 1; } }
    g.P = P; g.X = X; g.S = S;
    if (!P) { P = (uint8_t *)calloc(nb + 8, 1); g.P = P; }
    init_tables();
    memset(&out, 0, sizeof(out)); memset(&tail, 0, sizeof(tail));
    t0 = clock();
    if (run(&g, T, &out, &tail, NULL, 0, NULL, 0, 1) < 0) { fprintf(stderr, "encode failed\n"); return 1; }
    t1 = clock();
    f = fopen(argv[6], "wb"); if (!f) return 1;
    { uint64_t h = out.n; fwrite(&h, 8, 1, f); }
    fwrite(out.d, 1, out.n, f); fwrite(tail.d, 1, tail.n, f); fclose(f);
    Y = (uint8_t *)calloc(nb + 8, 1);
    t2 = clock();
    if (run(&g, Y, NULL, NULL, out.d, out.n, tail.d, tail.n, 0) < 0) { fprintf(stderr, "decode failed\n"); return 1; }
    t0 = t1 - t0; t1 = clock() - t2;
    for (i = 0; i < nb; i++) if (T[i] != Y[i]) { printf("MISMATCH at byte %zu\n", i); return 3; }
    mb = (double)nb / 1e6;
    printf("bytes=%zu model=%zu tail=%zu bits/value=%.4f enc_MBps=%.1f dec_MBps=%.1f BIT-EXACT\n", out.n + tail.n + 8, out.n, tail.n,
           8.0 * (out.n + tail.n + 8) / g.N, mb / ((double)t0 / CLOCKS_PER_SEC + 1e-9), mb / ((double)t1 / CLOCKS_PER_SEC + 1e-9));
    return 0;
}
