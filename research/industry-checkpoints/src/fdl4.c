/*
 * fdl4: lossless tensor coder for machine-learning data (weights, optimizer state, embeddings), library form of fastdelta4.
 * Lab prototype. Copyright (c) Sofia Budman.
 *
 *   size_t fdl4_bound (int W, size_t n);
 *   size_t fdl4_encode(int W, const void *target, const void *ref, size_t n, void *out, size_t cap, int threads);   0 = error
 *   int    fdl4_decode(const void *in, size_t inlen, const void *ref, void *out, size_t n, int threads);            0 = ok
 * W = 16 or 32 (bits per value, IEEE half / bfloat16 / float32 bit patterns). ref = the same tensor in an earlier version (previous
 * checkpoint, base model) or NULL. n = number of values. No global state: calls may run at the same time from different threads.
 *
 * Independent blocks of 2^20 values; each block picks DELTA (bit length of the ordered-number difference to ref, static rANS table per
 * exponent class of ref, low bits raw) or SINGLE (exponent field rANS-coded, sign + mantissa raw). 32-bit blocks whose values are all
 * 16-bit numbers (bfloat16 in the high half, or exact IEEE halves) are narrowed first. Whole-number arithmetic only: same bytes everywhere.
 *
 * Build: cc -O3 -pthread -shared -fPIC -o libfdl4.so fdl4.c        Windows: zig cc -O3 -shared -o fdl4.dll fdl4.c
 * Self-test program: cc -O3 -pthread -DFDL4_MAIN -o fdl4 fdl4.c     fdl4 <W> <target> <ref|-> [threads] [reps]
 */
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define FDL4_API __declspec(dllexport)
#else
#define _FILE_OFFSET_BITS 64
#include <pthread.h>
#include <time.h>
#define FDL4_API __attribute__((visibility("default")))
#endif
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef NL
#define NL 8                 /* interleaved rANS states (must be 4 or 8; NL | NLF << 4 goes into the header) */
#endif
#ifndef MERGED
#define MERGED 1             /* one-load decode table in SINGLE mode */
#endif
#ifndef NLF
#define NLF 8                /* independent bit streams in the fast modes */
#endif
#define HMAXD 8              /* longest prefix code, DELTA (tables of 256 entries per class) */
#define HMAXS 11             /* longest prefix code, SINGLE (one table of 2048 entries) */
#define HMAXT 9              /* longest prefix code, turbo DELTA (512 entries per class) */
#define MAXOWNT 15           /* classes with their own table in turbo DELTA */
#define SCALE 11
#define TOT (1 << SCALE)
#define RL (1u << 15)
#define NS 256
#define NSD 64
#define NC 256
#define MAXOWN 63
#define BLK ((size_t)1 << 20)
#define PROF_T0
#define PROF_ADD(v)

typedef struct { uint32_t xmax, rcp, bias; uint16_t cmpl, shift; } Enc;
typedef struct { uint32_t fc[NS]; uint8_t slot[TOT]; } Dec;   /* fc = frequency | start << 16 */
typedef struct { uint32_t hd[4][NC][NSD], hs[4][64][NS], hm[MAXOWN + 1][NSD], hT[4][NC][NS], hm2[MAXOWNT + 1][NS]; Enc enc[NC][NS]; Dec dec[NC]; uint32_t mt[TOT]; uint16_t hc[MAXOWN + 1][NS], htd[MAXOWN + 1][1 << HMAXD], htt[MAXOWNT + 1][1 << HMAXT], ht0[1 << HMAXS]; int level; uint8_t *lane[NLF];
                 uint8_t *sym, *cx, *tmp; uint16_t *words; size_t wcap; uint16_t *n16t, *n16r; } Scratch;

static int normalise(const uint32_t *h, int ns, uint16_t *f)
{
    uint64_t tot = 0; int s; long sum = 0;
    for (s = 0; s < ns; s++) tot += h[s];
    if (!tot) return 0;
    for (s = 0; s < ns; s++) { f[s] = 0; if (h[s]) { long v = (long)(((uint64_t)h[s] * TOT + tot / 2) / tot); if (v < 1) v = 1; f[s] = (uint16_t)v; sum += v; } }
    while (sum != TOT) {
        int best = -1;
        for (s = 0; s < ns; s++) if (f[s] > (sum > TOT ? 1 : 0) && (best < 0 || f[s] > f[best])) best = s;
        if (sum > TOT) { long d = sum - TOT; if (d > f[best] - 1) d = f[best] - 1; f[best] -= (uint16_t)d; sum -= d; }
        else { f[best] += (uint16_t)(TOT - sum); sum = TOT; }
    }
    return 1;
}
static void build_enc(Scratch *S, int c, const uint16_t *f, int ns)
{
    int s, cum = 0;
    for (s = 0; s < ns; s++) {
        Enc *e = &S->enc[c][s]; uint32_t fr = f[s];
        if (fr) {
            e->xmax = ((RL >> SCALE) << 16) * fr; e->cmpl = (uint16_t)(TOT - fr);
            if (fr < 2) { e->rcp = ~0u; e->shift = 0; e->bias = (uint32_t)cum + TOT - 1; }
            else { uint32_t sh = 0; while (fr > (1u << sh)) sh++; e->rcp = (uint32_t)(((1ull << (sh + 31)) + fr - 1) / fr); e->shift = (uint16_t)(sh - 1); e->bias = (uint32_t)cum; }
        }
        cum += (int)fr;
    }
}
/* rANS, 31-bit state, 16-bit renormalisation: at most one word per symbol, so no loop and no data-dependent branch */
static inline uint32_t put16(uint32_t v, uint16_t *restrict *p, const Enc *e)
{
    uint32_t m = v >= e->xmax, q;
    (*p)[-1] = (uint16_t)v; *p -= m; v >>= (m << 4);
    q = (uint32_t)(((uint64_t)v * e->rcp) >> 32) >> e->shift;
    return v + e->bias + q * e->cmpl;
}
static inline uint32_t get16(uint32_t v, const uint8_t **p, const Dec *t, uint8_t *sym)
{
    uint32_t m = v & (TOT - 1), s = t->slot[m], fc = t->fc[s], lt; uint16_t w;
    v = (fc & 0xFFFF) * (v >> SCALE) + m - (fc >> 16);
    memcpy(&w, *p, 2); lt = v < RL; v = (v << (lt << 4)) | (w & (0u - lt)); *p += 2 * lt; *sym = (uint8_t)s; return v;
}
/* SINGLE mode, one table: symbol | frequency << 8 | (slot - start) << 20 in one entry */
static inline uint32_t getm(uint32_t v, const uint8_t **p, const uint32_t *mt, uint8_t *sym)
{
    uint32_t e = mt[v & (TOT - 1)], lt; uint16_t w;
    v = ((e >> 8) & 0xFFF) * (v >> SCALE) + (e >> 20);
    memcpy(&w, *p, 2); lt = v < RL; v = (v << (lt << 4)) | (w & (0u - lt)); *p += 2 * lt; *sym = (uint8_t)e; return v;
}
/* log2 in 16.16 fixed point, whole-number arithmetic only, so the mode choice is identical on every machine */
static uint32_t ilog2q(uint32_t v)
{
    int e = 31 - __builtin_clz(v), b; uint64_t x = (uint64_t)v << (31 - e); uint32_t fr = 0;
    for (b = 0; b < 16; b++) { x = (x * x) >> 31; fr <<= 1; if (x >> 32) { fr |= 1; x >>= 1; } }
    return ((uint32_t)e << 16) | fr;
}
static uint64_t cost_row(const uint32_t *h, int ns)
{
    uint64_t t = 0, b = 0; uint32_t lt; int s;
    for (s = 0; s < ns; s++) t += h[s];
    if (!t) return 0;
    lt = ilog2q((uint32_t)t);
    for (s = 0; s < ns; s++) if (h[s]) b += (uint64_t)h[s] * (lt - ilog2q(h[s]));
    return b;
}

/* ---- prefix codes for the fast profile (whole-number arithmetic only) ----
 * lengths: start from the smallest length with count * 2^len >= total (never over-subscribed), clamp to maxlen, repair if the clamp
 * over-subscribed, then hand the unused code space to the most frequent symbols. Returns the coded size in bits. */
typedef struct { uint64_t w; int16_t a, b; } PMItem;       /* b < 0: leaf with symbol a; otherwise a package of items a and b of the level below */
static void pm_count(PMItem lv[][2 * NS], int level, int idx, uint8_t *len)
{
    const PMItem *it = &lv[level][idx];
    if (it->b < 0) len[it->a]++; else { pm_count(lv, level - 1, it->a, len); pm_count(lv, level - 1, it->b, len); }
}
/* optimal code lengths under a length limit (package-merge, Larmore & Hirschberg). Whole numbers only; ties are broken by symbol
   order, so every machine gets the same lengths. Returns the coded size in bits. */
static uint64_t huff_lengths(const uint32_t *h, int ns, int maxlen, uint8_t *len)
{
    PMItem lv[HMAXS][2 * NS]; int cnt[HMAXS], leaf[NS], n = 0, s, i, j, L; uint64_t bits = 0;
    for (s = 0; s < ns; s++) { len[s] = 0; if (h[s]) leaf[n++] = s; }
    if (!n) return 0;
    if (n == 1) { len[leaf[0]] = 1; return h[leaf[0]]; }
    for (i = 1; i < n; i++) { int v = leaf[i]; for (j = i; j > 0 && h[leaf[j - 1]] > h[v]; j--) leaf[j] = leaf[j - 1]; leaf[j] = v; }      /* stable sort by count */
    for (L = 0; L < maxlen; L++) {
        int np = L ? cnt[L - 1] / 2 : 0, il = 0, ip = 0, k = 0;
        while (il < n || ip < np) {
            uint64_t wp = ip < np ? lv[L - 1][2 * ip].w + lv[L - 1][2 * ip + 1].w : 0;
            if (il < n && (ip >= np || h[leaf[il]] <= wp)) { lv[L][k].w = h[leaf[il]]; lv[L][k].a = (int16_t)leaf[il]; lv[L][k].b = -1; il++; }
            else { lv[L][k].w = wp; lv[L][k].a = (int16_t)(2 * ip); lv[L][k].b = (int16_t)(2 * ip + 1); ip++; }
            k++;
        }
        cnt[L] = k;
    }
    for (i = 0; i < 2 * n - 2; i++) pm_count(lv, maxlen - 1, i, len);
    for (s = 0; s < ns; s++) bits += (uint64_t)h[s] * len[s];
    return bits;
}
static inline uint32_t bitrev(uint32_t v, int n) { uint32_t r = 0; int i; for (i = 0; i < n; i++) { r = (r << 1) | (v & 1); v >>= 1; } return r; }
/* canonical codes in (length, symbol) order; stored bit-reversed (streams are read from the low bit) as code | length << 12 */
static void huff_codes(const uint8_t *len, int ns, uint16_t *hc)
{
    uint32_t code = 0; int l, s;
    for (s = 0; s < ns; s++) hc[s] = 0;
    for (l = 1; l <= 11; l++) { for (s = 0; s < ns; s++) if (len[s] == l) { hc[s] = (uint16_t)(bitrev(code, l) | (uint32_t)l << 12); code++; } code <<= 1; }
}
/* decode table with 2^maxlen entries: symbol | length << 8 */
static void huff_table(const uint8_t *len, int ns, int maxlen, uint16_t *ht)
{
    uint32_t code = 0, k; int l, s;
    memset(ht, 0, sizeof(uint16_t) << maxlen);
    for (l = 1; l <= maxlen; l++) { for (s = 0; s < ns; s++) if (len[s] == l) { uint32_t r = bitrev(code, l); for (k = r; k < (1u << maxlen); k += 1u << l) ht[k] = (uint16_t)(s | l << 8); code++; } code <<= 1; }
}

#define FD_W 16
#define NSDW 18
#include "fdl4_tpl.h"
#undef NSDW
#define NSDW 34
#define FD_W 32
#include "fdl4_tpl.h"

/* 32-bit values that are really 16-bit: bfloat16 in the high half (kind 1) or exact IEEE half floats (kind 2) */
static inline int f32_to_f16(uint32_t u, uint16_t *h)
{
    uint32_t s = u >> 31, e = (u >> 23) & 0xFF, m = u & 0x7FFFFF;
    if (e == 0) { if (m) return 0; *h = (uint16_t)(s << 15); return 1; }
    if (e == 255) { if (m & 0x1FFF) return 0; *h = (uint16_t)((s << 15) | 0x7C00 | (m >> 13)); return 1; }
    if (e >= 113 && e <= 142) { if (m & 0x1FFF) return 0; *h = (uint16_t)((s << 15) | ((e - 112) << 10) | (m >> 13)); return 1; }
    if (e >= 103 && e <= 112) { uint32_t sh = 126 - e, v = 0x800000u | m; if (v & ((1u << sh) - 1)) return 0; *h = (uint16_t)((s << 15) | (v >> sh)); return 1; }
    return 0;
}
static inline uint32_t f16_to_f32(uint16_t h)
{
    uint32_t s = (uint32_t)(h >> 15), e = (h >> 10) & 0x1F, m = h & 0x3FF;
    if (e == 0) { int k = 0; if (!m) return s << 31; while (!(m & 0x400)) { m <<= 1; k++; } return (s << 31) | ((uint32_t)(113 - k) << 23) | ((m & 0x3FF) << 13); }
    if (e == 31) return (s << 31) | (0xFFu << 23) | (m << 13);
    return (s << 31) | ((e + 112) << 23) | (m << 13);
}

typedef struct {
    int W, decoding, err, level; size_t N, B, nblocks; const uint8_t *tg, *rf; uint8_t *back;       /* back: decode output */
    uint8_t *out; size_t cap; volatile long long pos; uint8_t *index;                        /* encode: append area and block index */
    const uint8_t *in; size_t inlen; volatile long next;
} Ctx;
#define PADB 64
#define HDR 24
#define IDX 12
static size_t blk_bound(int W, size_t n) { return (W == 32 ? n * 6 : n * 4) + 70000 + 64; }

/* 16-bit values stored as float32. kind 1: bfloat16 in the high half. kind 3: IEEE halves, normal numbers and zeros only
   (kind 2, with subnormals / infinities, uses the slow per-value functions above). Simple loops on restrict pointers: they vectorise. */
static uint32_t cv_lowor(const uint8_t *restrict s, size_t n) { uint32_t v = 0, u; size_t i; for (i = 0; i < n; i++) { memcpy(&u, s + 4 * i, 4); v |= u; } return v & 0xFFFFu; }
static uint32_t cv_bad(const uint8_t *restrict s, size_t n)
{
    uint32_t bad = 0, u; size_t i;
    for (i = 0; i < n; i++) { uint32_t a; memcpy(&u, s + 4 * i, 4); a = u & 0x7FFFFFFFu; bad |= (uint32_t)(a != 0) & ((uint32_t)(((a >> 23) - 113u) > 29u) | (uint32_t)((u & 0x1FFFu) != 0)); }
    return bad;
}
static void cv_hi(const uint8_t *restrict s, uint16_t *restrict d, size_t n) { uint32_t u; size_t i; for (i = 0; i < n; i++) { memcpy(&u, s + 4 * i, 4); d[i] = (uint16_t)(u >> 16); } }
static void cv_hcv(const uint8_t *restrict s, uint16_t *restrict d, size_t n)
{
    uint32_t u; size_t i;
    for (i = 0; i < n; i++) { uint32_t a, k; memcpy(&u, s + 4 * i, 4); a = u & 0x7FFFFFFFu; k = 0u - (uint32_t)(a != 0); d[i] = (uint16_t)(((u >> 16) & 0x8000u) | (((a >> 13) - 0x1C000u) & k)); }
}
static void cv_unhi(const uint16_t *restrict s, uint8_t *restrict d, size_t n) { uint32_t u; size_t i; for (i = 0; i < n; i++) { u = (uint32_t)s[i] << 16; memcpy(d + 4 * i, &u, 4); } }
static void cv_fcv(const uint16_t *restrict s, uint8_t *restrict d, size_t n)
{
    uint32_t u; size_t i;
    for (i = 0; i < n; i++) { uint32_t h = s[i], a = h & 0x7FFFu, k = 0u - (uint32_t)(a != 0); u = ((h & 0x8000u) << 16) | (((a + 0x1C000u) << 13) & k); memcpy(d + 4 * i, &u, 4); }
}
static size_t enc_job(const Ctx *C, Scratch *S, size_t off, size_t n, uint8_t *out)
{
    if (C->W == 16) return enc_block16(S, C->tg + off * 2, C->rf ? C->rf + off * 2 : NULL, n, out);
    {
        const uint8_t *T = C->tg + off * 4, *R = C->rf ? C->rf + off * 4 : NULL; size_t i; int kind = 0; uint32_t u, r = 0;
        if (!(cv_lowor(T, n) | (R ? cv_lowor(R, n) : 0))) { kind = 1; cv_hi(T, S->n16t, n); if (R) cv_hi(R, S->n16r, n); }
        else if (!(cv_bad(T, n) | (R ? cv_bad(R, n) : 0))) { kind = 3; cv_hcv(T, S->n16t, n); if (R) cv_hcv(R, S->n16r, n); }
        else {
            kind = 2;
            for (i = 0; i < n; i++) { memcpy(&u, T + 4 * i, 4); if (!f32_to_f16(u, &S->n16t[i])) { kind = 0; break; } if (R) { memcpy(&r, R + 4 * i, 4); if (!f32_to_f16(r, &S->n16r[i])) { kind = 0; break; } } }
        }
        if (kind) { out[0] = (uint8_t)(0x80 | kind); return 1 + enc_block16(S, (const uint8_t *)S->n16t, R ? (const uint8_t *)S->n16r : NULL, n, out + 1); }
        return enc_block32(S, T, R, n, out);
    }
}
static int dec_job(const Ctx *C, Scratch *S, const uint8_t *in, size_t blen, size_t off, size_t n)
{
    if (C->W == 16) return dec_block16(S, in, blen, C->rf ? C->rf + off * 2 : NULL, C->back + off * 2, n);
    if (blen < 1) return 1;
    if (in[0] & 0x80) {
        int kind = in[0] & 0x7F; size_t i; const uint8_t *R = C->rf ? C->rf + off * 4 : NULL; uint32_t r, u; uint8_t *B = C->back + off * 4;
        if (kind < 1 || kind > 3) return 1;
        if (R) {
            if (kind == 1) cv_hi(R, S->n16r, n);
            else if (kind == 3) cv_hcv(R, S->n16r, n);
            else for (i = 0; i < n; i++) { memcpy(&r, R + 4 * i, 4); S->n16r[i] = 0; f32_to_f16(r, &S->n16r[i]); }
        }
        if (dec_block16(S, in + 1, blen - 1, R ? (const uint8_t *)S->n16r : NULL, (uint8_t *)S->n16t, n)) return 1;
        if (kind == 1) cv_unhi(S->n16t, B, n);
        else if (kind == 3) cv_fcv(S->n16t, B, n);
        else for (i = 0; i < n; i++) { u = f16_to_f32(S->n16t[i]); memcpy(B + 4 * i, &u, 4); }
        return 0;
    }
    return dec_block32(S, in, blen, C->rf ? C->rf + off * 4 : NULL, C->back + off * 4, n);
}
static void *work(void *arg)
{
    Ctx *C = (Ctx *)arg; size_t B = C->B, bb = blk_bound(C->W, B); Scratch *S = (Scratch *)malloc(sizeof(Scratch)); uint8_t *buf = NULL, *pad = NULL;
    if (!S) { C->err = 1; return NULL; }
    S->sym = (uint8_t *)malloc(B + 16); S->cx = (uint8_t *)malloc(B + 16); S->tmp = (uint8_t *)malloc(B * 5 + 256); S->wcap = B + 256; S->words = (uint16_t *)malloc(S->wcap * 2);
    S->n16t = (uint16_t *)malloc((B + 8) * 2); S->n16r = (uint16_t *)malloc((B + 8) * 2); S->level = C->level;
    { int q; for (q = 0; q < NLF; q++) { S->lane[q] = C->decoding ? NULL : (uint8_t *)malloc((B / NLF + 2) * 6 + 64); if (!C->decoding && !S->lane[q]) C->err = 1; } }
    if (!C->decoding) buf = (uint8_t *)malloc(bb);
    if (!S->sym || !S->cx || !S->tmp || !S->words || !S->n16t || !S->n16r || (!C->decoding && !buf)) C->err = 1;
    while (!C->err) {
        size_t j = (size_t)__sync_fetch_and_add(&C->next, 1), off, n;
        if (j >= C->nblocks) break;
        off = j * B; n = off + B <= C->N ? B : C->N - off;
        if (!C->decoding) {
            size_t len = enc_job(C, S, off, n, buf); long long at = __sync_fetch_and_add(&C->pos, (long long)len); uint64_t a64 = (uint64_t)at; uint32_t l32 = (uint32_t)len;
            if ((size_t)at + len + 16 > C->cap) { C->err = 2; break; }
            memcpy(C->out + at, buf, len); memcpy(C->index + j * IDX, &a64, 8); memcpy(C->index + j * IDX + 8, &l32, 4);
        } else {
            uint64_t a64; uint32_t l32; const uint8_t *bp_; memcpy(&a64, C->index + j * IDX, 8); memcpy(&l32, C->index + j * IDX + 8, 4);
            if (a64 > C->inlen || l32 > C->inlen - a64 || l32 > bb) { C->err = 3; break; }
            bp_ = C->in + a64;
            if (C->inlen - a64 - l32 < PADB) {                  /* decoders may look a few bytes past a stream: give the last blocks a padded copy */
                if (!pad) pad = (uint8_t *)malloc(bb + PADB);
                if (!pad) { C->err = 1; break; }
                memcpy(pad, bp_, l32); memset(pad + l32, 0, PADB); bp_ = pad;
            }
            if (dec_job(C, S, bp_, l32, off, n)) { C->err = 4; break; }
        }
    }
    free(S->sym); free(S->cx); free(S->tmp); free(S->words); free(S->n16t); free(S->n16r); free(buf); free(pad); { int q; for (q = 0; q < NLF; q++) free(S->lane[q]); } free(S); return NULL;
}
#ifdef _WIN32
static DWORD WINAPI wthread(LPVOID a) { work(a); return 0; }
static void run(Ctx *C, int threads) { HANDLE h[256]; int i; if (threads <= 1) { work(C); return; } for (i = 0; i < threads; i++) h[i] = CreateThread(NULL, 0, wthread, C, 0, NULL); for (i = 0; i < threads; i++) { WaitForSingleObject(h[i], INFINITE); CloseHandle(h[i]); } }
#else
static void run(Ctx *C, int threads) { pthread_t h[256]; int i; if (threads <= 1) { work(C); return; } for (i = 0; i < threads; i++) pthread_create(&h[i], NULL, work, C); for (i = 0; i < threads; i++) pthread_join(h[i], NULL); }
#endif
static int nthreads(int threads, size_t nblocks) { if (threads < 1) threads = 1; if (threads > 256) threads = 256; if ((size_t)threads > nblocks) threads = (int)nblocks; return threads < 1 ? 1 : threads; }

FDL4_API size_t fdl4_bound(int W, size_t n)
{
    size_t nb = (n + BLK - 1) / BLK; return HDR + nb * IDX + (W == 32 ? n * 6 : n * 4) + nb * 70064 + 64;
}
/* level 0 = fast (prefix codes where they cost at most 3% more), 1 = compact (rANS everywhere),
   2 = turbo (16-bit values: one coded byte + one raw byte per value; other data as level 0) */
FDL4_API size_t fdl4_encode2(int W, const void *target, const void *ref, size_t n, void *out, size_t cap, int threads, int level)
{
    Ctx C; uint8_t *o = (uint8_t *)out; uint64_t n64 = n; size_t B = n < BLK ? (n ? n : 1) : BLK;
    if ((W != 16 && W != 32) || !o) return 0;
    memset(&C, 0, sizeof(C)); C.W = W; C.N = n; C.B = B; C.nblocks = (n + B - 1) / B; C.tg = (const uint8_t *)target; C.rf = (const uint8_t *)ref; C.level = level;
    if (cap < HDR + C.nblocks * IDX + 16) return 0;
    memcpy(o, "FDL4", 4); o[4] = (uint8_t)W; o[5] = (uint8_t)(NL | NLF << 4); o[6] = 0; o[7] = 0; memcpy(o + 8, &n64, 8); n64 = B; memcpy(o + 16, &n64, 8);
    C.out = o; C.cap = cap; C.index = o + HDR; C.pos = (long long)(HDR + C.nblocks * IDX);
    run(&C, nthreads(threads, C.nblocks));
    return C.err ? 0 : (size_t)C.pos;
}
FDL4_API size_t fdl4_encode(int W, const void *target, const void *ref, size_t n, void *out, size_t cap, int threads) { return fdl4_encode2(W, target, ref, n, out, cap, threads, 0); }
FDL4_API int fdl4_decode(const void *in, size_t inlen, const void *ref, void *out, size_t n, int threads)
{
    Ctx C; const uint8_t *p = (const uint8_t *)in; uint64_t n64, b64;
    if (inlen < HDR || memcmp(p, "FDL4", 4) || p[5] != (NL | NLF << 4)) return 1;
    memcpy(&n64, p + 8, 8); memcpy(&b64, p + 16, 8);
    if (n64 != n || !b64 || b64 > BLK || (n && b64 != (n < BLK ? n : BLK))) return 2;
    memset(&C, 0, sizeof(C)); C.W = p[4]; C.N = n; C.B = (size_t)b64; C.nblocks = (n + C.B - 1) / C.B; C.rf = (const uint8_t *)ref; C.back = (uint8_t *)out;
    if ((C.W != 16 && C.W != 32) || inlen < HDR + C.nblocks * IDX) return 3;
    C.in = p; C.inlen = inlen; C.index = (uint8_t *)p + HDR; C.decoding = 1;
    run(&C, nthreads(threads, C.nblocks));
    return C.err;
}

#ifdef FDL4_MAIN
#ifdef _WIN32
static double now(void) { LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c); return (double)c.QuadPart / (double)f.QuadPart; }
#define FSEEK _fseeki64
#define FTELL _ftelli64
#else
static double now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }
#define FSEEK fseeko
#define FTELL ftello
#endif
static uint8_t *slurp(const char *fn, size_t *n)
{
    FILE *f = fopen(fn, "rb"); uint8_t *b; long long sz;
    if (!f) return NULL;
    FSEEK(f, 0, SEEK_END); sz = FTELL(f); FSEEK(f, 0, SEEK_SET);
    b = (uint8_t *)malloc((size_t)sz + 16); if (b && fread(b, 1, (size_t)sz, f) != (size_t)sz) { free(b); b = NULL; }
    fclose(f); *n = (size_t)sz; return b;
}
int main(int argc, char **argv)
{
    size_t nb, rn = 0, n, cap, len = 0; int W, threads = 1, reps = 3, rep, level = 0; uint8_t *T, *R = NULL, *out, *back; double te = 1e9, td = 1e9, t0;
    if (argc < 4) { fprintf(stderr, "usage: fdl4 W target ref|- [threads] [reps] [level 0=fast 1=compact]\n"); return 2; }
    W = atoi(argv[1]); T = slurp(argv[2], &nb); if (!T) return 1;
    if (strcmp(argv[3], "-")) { R = slurp(argv[3], &rn); if (!R || rn != nb) { fprintf(stderr, "bad reference\n"); return 1; } }
    if (argc > 4) threads = atoi(argv[4]);
    if (argc > 5) reps = atoi(argv[5]);
    if (argc > 6) level = atoi(argv[6]);
    n = nb / (size_t)(W / 8); cap = fdl4_bound(W, n); out = (uint8_t *)malloc(cap); back = (uint8_t *)malloc(nb + 16); memset(out, 1, cap); memset(back, 1, nb);
    for (rep = 0; rep < reps + 1; rep++) { t0 = now(); len = fdl4_encode2(W, T, R, n, out, cap, threads, level); t0 = now() - t0; if (rep && t0 < te) te = t0; if (!len) { printf("ENCODE FAILED\n"); return 3; } }
    for (rep = 0; rep < reps + 1; rep++) { t0 = now(); if (fdl4_decode(out, len, R, back, n, threads)) { printf("DECODE FAILED\n"); return 3; } t0 = now() - t0; if (rep && t0 < td) td = t0; }
    if (memcmp(back, T, n * (size_t)(W / 8))) { printf("MISMATCH\n"); return 3; }
    printf("bytes=%zu pct=%.2f enc_MBps=%.0f dec_MBps=%.0f threads=%d BIT-EXACT\n", len, 100.0 * len / nb, nb / 1e6 / te, nb / 1e6 / td, threads);
    return 0;
}
#endif
