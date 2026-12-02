/* fdli - lossless coder for whole numbers (8/16/32/64-bit, signed or not, 1-D or a grid with a row length).
 *
 * Why it exists: the codec's float paths were also carrying integer streams (a checkpoint's integer tensors, the whole
 * numbers recovered from "float = reference + n * step" data, quantisation residuals), and lost to generic coders
 * there. This is the integer path of our own.
 *
 * How a stream is coded
 *   1. prediction, exact in 64-bit wrapping arithmetic, one rule for the stream, chosen by coded cost:
 *        0 none (values minus the smallest one)      1 (1-L)         2 (1-L)^2        3 (1-L)(1-U)
 *        4 (1-L)^2 (1-U)                             5 median of left, upper, left+upper-diagonal (LOCO-I)
 *        6 (1-U)                 L = the previous value, U = the value one row up (needs a row length)
 *      residuals are folded to unsigned (zigzag)
 *   2. token: a value below 16 is its own token; above, token = bit length and the two bits after the leading one
 *      (256 tokens cover 64 bits), the remaining bits are written as they are. A block whose values are all below
 *      256 may use the value itself as the token.
 *   3. context for the token, chosen per block by coded cost: none | bit length of the previous value | mean bit
 *      length of the previous value and the value one row up
 *   4. tokens: static 12-bit frequency tables per block and context, four interleaved rANS states, 16-bit words
 *
 * Whole-number arithmetic only, including the encoder's choices (the cost table is a fixed-point log2 computed with
 * integers), so every compiler and CPU writes and reads the same bytes. Little-endian hosts.
 *
 * Copyright (c) 2026 Sofia Budman.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define FDLI_API __declspec(dllexport)
#else
#define FDLI_API __attribute__((visibility("default")))
#endif

#define BLKV ((size_t)1 << 18)
#define PB 12
#define PT (1u << PB)
#define NSYM 256
#define NCTX 16
#define RLOW (1u << 16)
#define HDR 48                /* magic, version, width, signed, predictor, n, row length, minimum, blocks, 0, checksum of the values */
#define NPRED 7
#define PRED_RAW 255
#define VERSION 1

static const uint8_t KH[NPRED] = {0, 1, 2, 1, 2, 0, 0}, KV[NPRED] = {0, 0, 0, 1, 1, 0, 1};
static const uint8_t NEEDS_ROWS[NPRED] = {0, 0, 0, 1, 1, 1, 1};

typedef struct {
    uint8_t *tok, *dir, *nbl, *ctx, *bits, *rans;
    uint32_t h[NCTX][NSYM];
    uint16_t F[NCTX][NSYM], S[NCTX][NSYM];
    uint8_t slot[NCTX][PT];
} Wk;

static uint32_t LG[PT + 1];
static int lg_ready;

static uint32_t ilog2fix(uint32_t x)                 /* log2(x) * 65536, rounded down, integers only */
{
    uint32_t n = 31u - (uint32_t)__builtin_clz(x), r = n << 16;
    uint64_t y = (uint64_t)x << (31 - n);
    for (int i = 15; i >= 0; i--) {
        y = (y * y) >> 31;
        if (y >> 32) { r |= 1u << i; y >>= 1; }
    }
    return r;
}

static void lg_init(void)
{
    if (lg_ready) return;
    for (uint32_t i = 1; i <= PT; i++) LG[i] = ilog2fix(i);
    lg_ready = 1;
}

static inline int bl64(uint64_t v) { return v ? 64 - __builtin_clzll(v) : 0; }
static inline int bl32(uint32_t v) { return v ? 32 - __builtin_clz(v) : 0; }

/* counts -> frequencies that sum to PT, every used symbol at least 1 */
static void normalise(const uint32_t *cnt, uint32_t total, uint16_t *f)
{
    uint32_t sum = 0;
    int big = -1;
    for (int s = 0; s < NSYM; s++) {
        if (!cnt[s]) { f[s] = 0; continue; }
        uint64_t v = ((uint64_t)cnt[s] << PB) / total;
        if (!v) v = 1;
        f[s] = (uint16_t)v; sum += (uint32_t)v;
        if (big < 0 || cnt[s] > cnt[big]) big = s;
    }
    if (sum <= PT) { f[big] = (uint16_t)(f[big] + (PT - sum)); return; }
    uint32_t over = sum - PT;
    while (over) {
        int b = -1;
        for (int s = 0; s < NSYM; s++) if (f[s] > 1 && (b < 0 || f[s] > f[b])) b = s;
        uint32_t take = (uint32_t)f[b] - 1; if (take > over) take = over;
        f[b] = (uint16_t)(f[b] - take); over -= take;
    }
}

static uint64_t tokenise(const uint64_t *u, size_t m, uint8_t *tok, uint8_t *nbl, uint64_t *any)
{
    uint64_t raw = 0, mx = 0;
    for (size_t i = 0; i < m; i++) {
        uint64_t v = u[i]; mx |= v;
        if (v < 16) { tok[i] = (uint8_t)v; nbl[i] = (uint8_t)bl64(v); }
        else {
            int n = 63 - __builtin_clzll(v);
            tok[i] = (uint8_t)(16 + (n - 4) * 4 + (int)((v >> (n - 2)) & 3));
            nbl[i] = (uint8_t)(n + 1 > 15 ? 15 : n + 1);
            raw += (uint64_t)(n - 2);
        }
    }
    *any = mx; return raw;
}

static void fill_ctx(const uint8_t *nbl, size_t m, size_t stride, int mode, uint8_t *ctx)
{
    if (mode == 0) { memset(ctx, 0, m); return; }
    ctx[0] = 0;
    if (mode == 1) { for (size_t i = 1; i < m; i++) ctx[i] = nbl[i - 1]; return; }
    for (size_t i = 1; i < m; i++) {
        unsigned up = i >= stride ? nbl[i - stride] : 0;
        ctx[i] = (uint8_t)((nbl[i - 1] + up + 1) >> 1);
    }
}

/* coded size of the tokens with the block's own tables, tables included, in 1/65536 bit */
static uint64_t hist_cost(Wk *W, const uint8_t *sym, size_t m)
{
    uint16_t f[NSYM];
    uint64_t c = 0;
    memset(W->h, 0, sizeof W->h);
    for (size_t i = 0; i < m; i++) W->h[W->ctx[i]][sym[i]]++;
    for (int k = 0; k < NCTX; k++) {
        uint32_t total = 0; int last = -1;
        for (int s = 0; s < NSYM; s++) if (W->h[k][s]) { total += W->h[k][s]; last = s; }
        if (!total) continue;
        normalise(W->h[k], total, f);
        uint64_t tb = 8;
        for (int s = 0; s <= last; s++) {
            if (!f[s]) { tb += 1; continue; }
            tb += 5 + (uint64_t)(bl32(f[s]) - 1);
            c += (uint64_t)W->h[k][s] * (((uint64_t)PB << 16) - LG[f[s]]);
        }
        c += tb << 16;
    }
    return c;
}

/* best configuration of one block: cfg = context mode | direct << 2; returns its cost in 1/65536 bit */
static uint64_t block_cost(Wk *W, const uint64_t *u, size_t m, size_t stride, int *cfg)
{
    uint64_t any, raw = tokenise(u, m, W->tok, W->nbl, &any), best = ~(uint64_t)0;
    int direct = any < 256, nm = (stride && stride < m) ? 3 : 2;
    if (direct) for (size_t i = 0; i < m; i++) W->dir[i] = (uint8_t)u[i];
    for (int mode = 0; mode < nm; mode++) {
        fill_ctx(W->nbl, m, stride, mode, W->ctx);
        uint64_t c = hist_cost(W, W->tok, m) + (raw << 16);
        if (c < best) { best = c; *cfg = mode; }
        if (direct) {
            c = hist_cost(W, W->dir, m);
            if (c < best) { best = c; *cfg = mode | 4; }
        }
    }
    return best + ((uint64_t)(8 * 11) << 16);
}

typedef struct { uint8_t *p; uint64_t acc; int nb; } BW;
static inline void bw_put(BW *w, uint64_t v, int n)        /* n <= 32 */
{
    w->acc |= v << w->nb; w->nb += n;
    if (w->nb >= 32) { uint32_t t = (uint32_t)w->acc; memcpy(w->p, &t, 4); w->p += 4; w->acc >>= 32; w->nb -= 32; }
}
static inline uint8_t *bw_end(BW *w)
{
    while (w->nb > 0) { *w->p++ = (uint8_t)w->acc; w->acc >>= 8; w->nb -= 8; }
    return w->p;
}
typedef struct { const uint8_t *p, *end; uint64_t acc; int nb; } BR;
static inline uint64_t br_get(BR *r, int n)                /* n <= 32; past the end the stream reads as zeros */
{
    if (r->nb < n) {
        uint32_t t = 0; size_t left = (size_t)(r->end - r->p);
        if (left >= 4) { memcpy(&t, r->p, 4); r->p += 4; } else { memcpy(&t, r->p, left); r->p += left; }
        r->acc |= (uint64_t)t << r->nb; r->nb += 32;
    }
    uint64_t v = r->acc & (((uint64_t)1 << n) - 1);
    r->acc >>= n; r->nb -= n;
    return v;
}

static inline void wr32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static inline void wr64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }
static inline uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static inline uint64_t rd64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }

static uint64_t hash64(const uint8_t *p, size_t len)          /* checksum of the original bytes; a wrong raw bit cannot pass unnoticed */
{
    uint64_t h = 0x9E3779B97F4A7C15ull ^ (uint64_t)len, v;
    for (; len >= 8; p += 8, len -= 8) { memcpy(&v, p, 8); h = (h ^ v) * 0x9E3779B97F4A7C15ull; h ^= h >> 29; }
    v = 0; memcpy(&v, p, len);
    h = (h ^ v) * 0xBF58476D1CE4E5B9ull; h ^= h >> 32; h *= 0x94D049BB133111EBull; return h ^ (h >> 29);
}

/* block: flags u8, context mask u16, bit-stream bytes u32, rANS bytes u32 | bit stream (tables, raw bits) | rANS */
static size_t encode_block(Wk *W, const uint64_t *u, size_t m, size_t stride, int cfg, uint8_t *out, size_t cap)
{
    uint64_t any;
    tokenise(u, m, W->tok, W->nbl, &any);
    int mode = cfg & 3, direct = cfg >> 2;
    const uint8_t *sym = W->tok;
    if (direct) { for (size_t i = 0; i < m; i++) W->dir[i] = (uint8_t)u[i]; sym = W->dir; }
    fill_ctx(W->nbl, m, stride, mode, W->ctx);
    memset(W->h, 0, sizeof W->h);
    for (size_t i = 0; i < m; i++) W->h[W->ctx[i]][sym[i]]++;
    BW bw = {W->bits, 0, 0};
    unsigned mask = 0;
    for (int k = 0; k < NCTX; k++) {
        uint32_t total = 0; int last = -1;
        for (int s = 0; s < NSYM; s++) if (W->h[k][s]) { total += W->h[k][s]; last = s; }
        if (!total) continue;
        mask |= 1u << k;
        normalise(W->h[k], total, W->F[k]);
        uint32_t acc = 0;
        for (int s = 0; s < NSYM; s++) { W->S[k][s] = (uint16_t)acc; acc += W->F[k][s]; }
        bw_put(&bw, (uint64_t)last, 8);
        for (int s = 0; s <= last; s++) {
            uint32_t f = W->F[k][s];
            if (!f) { bw_put(&bw, 0, 1); continue; }
            int L = bl32(f);
            bw_put(&bw, 1, 1); bw_put(&bw, (uint64_t)L, 4); bw_put(&bw, f & ((1u << (L - 1)) - 1), L - 1);
        }
    }
    if (!direct)
        for (size_t i = 0; i < m; i++) {
            uint64_t v = u[i];
            if (v < 16) continue;
            int r = 63 - __builtin_clzll(v) - 2;
            uint64_t low = v & (((uint64_t)1 << r) - 1);
            if (r > 31) { bw_put(&bw, low & 0x7FFFFFFFu, 31); bw_put(&bw, low >> 31, r - 31); }
            else bw_put(&bw, low, r);
        }
    size_t blen = (size_t)(bw_end(&bw) - W->bits);
    size_t rcap = 2 * m + 64;
    uint8_t *wend = W->rans + rcap, *wp = wend;
    uint32_t x[4] = {RLOW, RLOW, RLOW, RLOW};
    for (size_t i = m; i-- > 0;) {
        uint32_t fr = W->F[W->ctx[i]][sym[i]], xi = x[i & 3];
        if ((uint64_t)xi >= ((uint64_t)fr << 20)) { uint16_t t = (uint16_t)xi; wp -= 2; memcpy(wp, &t, 2); xi >>= 16; }
        x[i & 3] = ((xi / fr) << PB) + (xi % fr) + W->S[W->ctx[i]][sym[i]];
    }
    size_t rlen = 16 + (size_t)(wend - wp), need = 11 + blen + rlen;
    if (need > cap) return 0;
    out[0] = (uint8_t)cfg; out[1] = (uint8_t)mask; out[2] = (uint8_t)(mask >> 8);
    wr32(out + 3, (uint32_t)blen); wr32(out + 7, (uint32_t)rlen);
    memcpy(out + 11, W->bits, blen);
    for (int j = 0; j < 4; j++) wr32(out + 11 + blen + 4 * (size_t)j, x[j]);
    memcpy(out + 11 + blen + 16, wp, (size_t)(wend - wp));
    return need;
}

static int decode_block(Wk *W, const uint8_t *in, size_t len, uint64_t *u, size_t m, size_t stride)
{
    if (len < 11) return -1;
    int cfg = in[0], mode = cfg & 3, direct = cfg >> 2;
    unsigned mask = in[1] | (unsigned)in[2] << 8;
    size_t blen = rd32(in + 3), rlen = rd32(in + 7);
    if (cfg > 7 || mode > 2 || (mode == 2 && !stride) || blen > len - 11 || rlen != len - 11 - blen || rlen < 16) return -1;
    BR br = {in + 11, in + 11 + blen, 0, 0};
    for (int k = 0; k < NCTX; k++) {
        if (!(mask >> k & 1)) continue;
        int last = (int)br_get(&br, 8);
        uint32_t acc = 0;
        memset(W->F[k], 0, sizeof W->F[k]);
        for (int s = 0; s <= last; s++) {
            W->S[k][s] = (uint16_t)acc;
            if (!br_get(&br, 1)) continue;
            int L = (int)br_get(&br, 4);
            if (L < 1 || L > 13) return -1;
            uint32_t f = (1u << (L - 1)) | (uint32_t)br_get(&br, L - 1);
            if (f > PT - acc) return -1;
            W->F[k][s] = (uint16_t)f;
            memset(W->slot[k] + acc, s, f);
            acc += f;
        }
        if (acc != PT) return -1;
    }
    const uint8_t *rp = in + 11 + blen, *rend = rp + rlen;
    uint32_t x[4];
    for (int j = 0; j < 4; j++) { x[j] = rd32(rp); rp += 4; }
    uint8_t *nbl = W->nbl;
    for (size_t i = 0; i < m; i++) {
        unsigned k = 0;
        if (mode && i) {
            k = nbl[i - 1];
            if (mode == 2) k = (k + (i >= stride ? nbl[i - stride] : 0u) + 1) >> 1;
        }
        if (!(mask >> k & 1)) return -1;
        uint32_t xi = x[i & 3], sl = xi & (PT - 1);
        unsigned s = W->slot[k][sl];
        xi = (uint32_t)W->F[k][s] * (xi >> PB) + sl - W->S[k][s];
        if (xi < RLOW) {
            if (rend - rp < 2) return -1;
            uint16_t t; memcpy(&t, rp, 2); rp += 2;
            xi = (xi << 16) | t;
        }
        x[i & 3] = xi;
        if (direct || s < 16) { u[i] = s; nbl[i] = (uint8_t)bl32(s); }
        else {
            int n = 4 + (int)((s - 16) >> 2), r = n - 2;
            uint64_t low = r > 31 ? br_get(&br, 31) | br_get(&br, r - 31) << 31 : br_get(&br, r);
            u[i] = (uint64_t)1 << n | (uint64_t)((s - 16) & 3) << r | low;
            nbl[i] = (uint8_t)(n + 1 > 15 ? 15 : n + 1);
        }
    }
    if (rp != rend || x[0] != RLOW || x[1] != RLOW || x[2] != RLOW || x[3] != RLOW) return -1;
    return 0;
}

static inline uint64_t med(uint64_t a, uint64_t b, uint64_t c)
{
    int64_t sa = (int64_t)a, sb = (int64_t)b, sc = (int64_t)c, lo = sa < sb ? sa : sb, hi = sa < sb ? sb : sa;
    if (sc >= hi) return (uint64_t)lo;
    if (sc <= lo) return (uint64_t)hi;
    return a + b - c;
}
static inline uint64_t zig(uint64_t r) { return (r << 1) ^ (uint64_t)((int64_t)r >> 63); }
static inline uint64_t unzig(uint64_t z) { return (z >> 1) ^ (0 - (z & 1)); }

/* x -> folded residuals of predictor p (p != 0) */
static void residuals(const uint64_t *x, uint64_t *r, size_t n, size_t s, int p)
{
    if (p == 5) {
        for (size_t i = 0; i < n; i++) {
            uint64_t a = i ? x[i - 1] : 0, pr = a;
            if (i >= s) pr = med(a, x[i - s], i > s ? x[i - s - 1] : 0);
            r[i] = zig(x[i] - pr);
        }
        return;
    }
    memcpy(r, x, n * 8);
    for (int k = 0; k < KH[p]; k++) for (size_t i = n; i-- > 1;) r[i] -= r[i - 1];
    for (int k = 0; k < KV[p]; k++) for (size_t i = n; i-- > s;) r[i] -= r[i - s];
    for (size_t i = 0; i < n; i++) r[i] = zig(r[i]);
}

static void rebuild(uint64_t *r, size_t n, size_t s, int p)
{
    for (size_t i = 0; i < n; i++) r[i] = unzig(r[i]);
    if (p == 5) {
        for (size_t i = 0; i < n; i++) {
            uint64_t a = i ? r[i - 1] : 0, pr = a;
            if (i >= s) pr = med(a, r[i - s], i > s ? r[i - s - 1] : 0);
            r[i] += pr;
        }
        return;
    }
    for (int k = 0; k < KV[p]; k++) for (size_t i = s; i < n; i++) r[i] += r[i - s];
    for (int k = 0; k < KH[p]; k++) for (size_t i = 1; i < n; i++) r[i] += r[i - 1];
}

static Wk *wk_new(void)
{
    Wk *W = (Wk *)calloc(1, sizeof(Wk));
    if (!W) return NULL;
    W->tok = (uint8_t *)malloc(4 * BLKV); W->bits = (uint8_t *)malloc(8 * BLKV + NCTX * NSYM * 2 + 64); W->rans = (uint8_t *)malloc(2 * BLKV + 64);
    if (!W->tok || !W->bits || !W->rans) { free(W->tok); free(W->bits); free(W->rans); free(W); return NULL; }
    W->dir = W->tok + BLKV; W->nbl = W->dir + BLKV; W->ctx = W->nbl + BLKV;
    return W;
}
static void wk_free(Wk *W) { if (W) { free(W->tok); free(W->bits); free(W->rans); free(W); } }

FDLI_API size_t fdli_bound(size_t n, int w) { return HDR + n * (size_t)w + 64; }

static size_t store_raw(const void *src, size_t n, int w, int sgn, uint8_t *o, size_t cap)
{
    if (cap < HDR + n * (size_t)w) return 0;
    memset(o, 0, HDR); memcpy(o, "FDLI", 4);
    o[4] = VERSION; o[5] = (uint8_t)w; o[6] = (uint8_t)sgn; o[7] = PRED_RAW; wr64(o + 8, n); wr64(o + 40, hash64((const uint8_t *)src, n * (size_t)w));
    memcpy(o + HDR, src, n * (size_t)w);
    return HDR + n * (size_t)w;
}

/* -> bytes written, 0 on failure (bad arguments, no memory, cap below fdli_bound) */
FDLI_API size_t fdli_encode(const void *src, size_t n, int w, int is_signed, size_t stride, void *out, size_t cap)
{
    if ((w != 1 && w != 2 && w != 4 && w != 8) || cap < fdli_bound(n, w)) return 0;
    lg_init();
    uint8_t *o = (uint8_t *)out;
    if (stride >= n) stride = 0;
    size_t nblk = (n + BLKV - 1) / BLKV;
    uint64_t *x = (uint64_t *)malloc((n + 1) * 8), *best = (uint64_t *)malloc((n + 1) * 8), *tr = (uint64_t *)malloc((n + 1) * 8);
    Wk *W = wk_new();
    size_t res = 0;
    if (!x || !best || !tr || !W) goto done;
    const uint8_t *sp = (const uint8_t *)src;
    for (size_t i = 0; i < n; i++) {
        if (w == 1) x[i] = is_signed ? (uint64_t)(int64_t)(int8_t)sp[i] : sp[i];
        else if (w == 2) { uint16_t t; memcpy(&t, sp + 2 * i, 2); x[i] = is_signed ? (uint64_t)(int64_t)(int16_t)t : t; }
        else if (w == 4) { uint32_t t; memcpy(&t, sp + 4 * i, 4); x[i] = is_signed ? (uint64_t)(int64_t)(int32_t)t : t; }
        else memcpy(&x[i], sp + 8 * i, 8);
    }
    int64_t mn = n ? (int64_t)x[0] : 0;
    for (size_t i = 1; i < n; i++) if ((int64_t)x[i] < mn) mn = (int64_t)x[i];
    uint64_t bestc = ~(uint64_t)0; int bp = 0;
    size_t step = nblk > 8 ? nblk / 8 : 1;
    for (int p = 0; p < NPRED; p++) {
        if (NEEDS_ROWS[p] && !stride) continue;
        if (p == 0) for (size_t i = 0; i < n; i++) tr[i] = x[i] - (uint64_t)mn;
        else residuals(x, tr, n, stride, p);
        uint64_t c = 0; int cfg;
        for (size_t b = 0; b < nblk; b += step) {
            size_t a = b * BLKV, m = n - a < BLKV ? n - a : BLKV;
            c += block_cost(W, tr + a, m, stride, &cfg);
        }
        if (c < bestc) { bestc = c; bp = p; uint64_t *t = best; best = tr; tr = t; }
    }
    memset(o, 0, HDR); memcpy(o, "FDLI", 4);
    o[4] = VERSION; o[5] = (uint8_t)w; o[6] = (uint8_t)is_signed; o[7] = (uint8_t)bp;
    wr64(o + 8, n); wr64(o + 16, stride); wr64(o + 24, (uint64_t)mn); wr32(o + 32, (uint32_t)nblk); wr64(o + 40, hash64(sp, n * (size_t)w));
    size_t pos = HDR + 4 * nblk, lim = HDR + n * (size_t)w;      /* at or above the raw size: stored raw instead */
    int ok = 1;
    for (size_t b = 0; b < nblk && ok; b++) {
        size_t a = b * BLKV, m = n - a < BLKV ? n - a : BLKV; int cfg;
        block_cost(W, best + a, m, stride, &cfg);
        size_t l = pos < lim ? encode_block(W, best + a, m, stride, cfg, o + pos, lim - pos) : 0;
        if (!l) { ok = 0; break; }
        wr32(o + HDR + 4 * b, (uint32_t)l); pos += l;
    }
    res = ok ? pos : store_raw(src, n, w, is_signed, o, cap);
done:
    free(x); free(best); free(tr); wk_free(W);
    return res;
}

/* 0 = decoded; negative = the stream is damaged or does not match n and w */
FDLI_API int fdli_decode(const void *in, size_t inlen, void *dst, size_t n, int w)
{
    const uint8_t *p = (const uint8_t *)in;
    if (inlen < HDR || memcmp(p, "FDLI", 4) || p[4] != VERSION || p[5] != w || rd64(p + 8) != n) return -1;
    if (w != 1 && w != 2 && w != 4 && w != 8) return -1;
    int pred = p[7];
    if (pred == PRED_RAW) {
        if (inlen != HDR + n * (size_t)w) return -2;
        memcpy(dst, p + HDR, n * (size_t)w); return hash64((const uint8_t *)dst, n * (size_t)w) == rd64(p + 40) ? 0 : -7;
    }
    uint64_t stride64 = rd64(p + 16), mn = rd64(p + 24);
    size_t nblk = rd32(p + 32), stride = (size_t)stride64;
    if (pred >= NPRED || stride64 >= (n ? n : 1) || (NEEDS_ROWS[pred] && !stride) || nblk != (n + BLKV - 1) / BLKV) return -3;
    if ((inlen - HDR) / 4 < nblk) return -3;
    uint64_t *u = (uint64_t *)malloc((n + 1) * 8);
    Wk *W = wk_new();
    int rc = -4;
    if (!u || !W) goto done;
    size_t pos = HDR + 4 * nblk;
    for (size_t b = 0; b < nblk; b++) {
        size_t a = b * BLKV, m = n - a < BLKV ? n - a : BLKV, l = rd32(p + HDR + 4 * b);
        if (l > inlen - pos || decode_block(W, p + pos, l, u + a, m, stride)) { rc = -5; goto done; }
        pos += l;
    }
    if (pos != inlen) { rc = -6; goto done; }
    if (pred == 0) for (size_t i = 0; i < n; i++) u[i] += mn;
    else rebuild(u, n, stride, pred);
    uint8_t *d = (uint8_t *)dst;
    for (size_t i = 0; i < n; i++) {
        if (w == 1) d[i] = (uint8_t)u[i];
        else if (w == 2) { uint16_t t = (uint16_t)u[i]; memcpy(d + 2 * i, &t, 2); }
        else if (w == 4) { uint32_t t = (uint32_t)u[i]; memcpy(d + 4 * i, &t, 4); }
        else memcpy(d + 8 * i, &u[i], 8);
    }
    rc = hash64(d, n * (size_t)w) == rd64(p + 40) ? 0 : -7;
done:
    free(u); wk_free(W);
    return rc;
}
