/*
 * fastdelta4: fast lossless coder for model checkpoints (lab prototype; Windows and Linux; integer arithmetic only in the
 * model, so every platform writes the same bytes).
 * Independent blocks of B values; each block picks the cheaper of:
 *   DELTA  (needs the previous checkpoint): bit length of zigzag(ord(target) - ord(reference)) coded with a static rANS table
 *          chosen by the exponent field of the reference weight; the remaining low bits raw.
 *   SINGLE (no reference): exponent field of the target coded with a static rANS table (optionally chosen by a side context
 *          byte, e.g. the exponent of another already-decoded tensor); sign and mantissa raw.
 * Tables are sent per block; nothing is learned while coding; blocks decode independently (threads, random access).
 *   fastdelta4 <W: 16|32> <target> <reference|-> <side.u8|-> <out|-> [threads=1] [block=1048576] [reps=3]
 * Build: zig cc -O3 -o fastdelta4.exe fastdelta4.c        Linux: zig cc -target x86_64-linux-musl -O3 -pthread -static -o fastdelta4 fastdelta4.c -lm
 */
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#define _FILE_OFFSET_BITS 64
#include <pthread.h>
#include <time.h>
#endif
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef NL
#define NL 4
#endif
#ifndef MERGED
#define MERGED 0
#endif
#define SCALE 11
#define TOT (1 << SCALE)
#define RL (1u << 15)
#define NS 256
#define NSD 64
#define NC 256

typedef struct { uint32_t xmax, rcp, bias; uint16_t cmpl, shift; } Enc;
#define MAXOWN 63
typedef struct { uint32_t fc[NS]; uint8_t slot[TOT]; } Dec;   /* fc = frequency | start << 16 */
typedef struct { uint32_t hd[4][NC][NSD], hs[4][64][NS], hm[MAXOWN + 1][NSD]; Enc enc[NC][NS]; Dec dec[NC]; uint32_t mt[TOT]; uint8_t *sym, *cx, *tmp; uint16_t *words; size_t wcap; uint16_t *n16t, *n16r; } Scratch;

static int W; static size_t N, B, nblocks; static const uint8_t *Tg, *Rf, *Sd; static uint8_t *Back;
static uint8_t **blk; static size_t *blen_, *boff; static volatile long nextjob; static int decoding; static const uint8_t *instream;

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
/* rANS with a 31-bit state and 16-bit renormalisation: at most one word per symbol, so no loop and no data-dependent branch */
static inline uint32_t put16(uint32_t v, uint16_t *restrict *p, const Enc *e)
{
    uint32_t m = v >= e->xmax, q;
    (*p)[-1] = (uint16_t)v; *p -= m; v >>= (m << 4);              /* shift by 0 or 16: no branch */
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
/* log2 in 16.16 fixed point with whole-number arithmetic only, so the mode choice is identical on every machine */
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

#ifdef PROFILE
static double now(void);
static double prof_e1, prof_e2, prof_e3, prof_d1, prof_d2;
#define PROF_T0 double pt_ = now(), pn_;
#define PROF_ADD(v) pn_ = now(); v += pn_ - pt_; pt_ = pn_;
#else
#define PROF_T0
#define PROF_ADD(v)
#endif
#define FD_W 16
#include "fd4_tpl.h"
#define FD_W 32
#include "fd4_tpl.h"

/* 32-bit values that are really 16-bit: bf16 stored in the high half (kind 1) or exact IEEE half floats (kind 2) */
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
static size_t enc_job(Scratch *S, size_t off, size_t n, uint8_t *out)
{
    const uint8_t *X = Sd ? Sd + off : NULL;
    if (W == 16) return enc_block16(S, Tg + off * 2, Rf ? Rf + off * 2 : NULL, X, n, out);
    {
        const uint8_t *T = Tg + off * 4, *R = Rf ? Rf + off * 4 : NULL; size_t i; int kind = 1; uint32_t u, r = 0;
        for (i = 0; i < n; i++) { memcpy(&u, T + 4 * i, 4); if (R) memcpy(&r, R + 4 * i, 4); if ((u | r) & 0xFFFF) { kind = 0; break; } S->n16t[i] = (uint16_t)(u >> 16); S->n16r[i] = (uint16_t)(r >> 16); }
        if (!kind) {
            kind = 2;
            for (i = 0; i < n; i++) { memcpy(&u, T + 4 * i, 4); if (!f32_to_f16(u, &S->n16t[i])) { kind = 0; break; } if (R) { memcpy(&r, R + 4 * i, 4); if (!f32_to_f16(r, &S->n16r[i])) { kind = 0; break; } } }
        }
        if (kind) { out[0] = (uint8_t)(0x80 | kind); return 1 + enc_block16(S, (const uint8_t *)S->n16t, R ? (const uint8_t *)S->n16r : NULL, X, n, out + 1); }
        return enc_block32(S, T, R, X, n, out);
    }
}
static void dec_job(Scratch *S, const uint8_t *in, size_t off, size_t n)
{
    const uint8_t *X = Sd ? Sd + off : NULL;
    if (W == 16) { dec_block16(S, in, Rf ? Rf + off * 2 : NULL, X, Back + off * 2, n); return; }
    if (in[0] & 0x80) {
        int kind = in[0] & 0x7F; size_t i; const uint8_t *R = Rf ? Rf + off * 4 : NULL; uint32_t r, u;
        if (R) for (i = 0; i < n; i++) { memcpy(&r, R + 4 * i, 4); if (kind == 1) S->n16r[i] = (uint16_t)(r >> 16); else f32_to_f16(r, &S->n16r[i]); }
        dec_block16(S, in + 1, R ? (const uint8_t *)S->n16r : NULL, X, (uint8_t *)S->n16t, n);
        for (i = 0; i < n; i++) { u = kind == 1 ? (uint32_t)S->n16t[i] << 16 : f16_to_f32(S->n16t[i]); memcpy(Back + (off + i) * 4, &u, 4); }
    } else dec_block32(S, in, Rf ? Rf + off * 4 : NULL, X, Back + off * 4, n);
}
static void *work(void *arg)
{
    Scratch *S = (Scratch *)malloc(sizeof(Scratch)); (void)arg;
    S->sym = (uint8_t *)malloc(B + 16); S->cx = (uint8_t *)malloc(B + 16); S->tmp = (uint8_t *)malloc(B * 5 + 256); S->wcap = B + 256; S->words = (uint16_t *)malloc(S->wcap * 2);
    S->n16t = (uint16_t *)malloc((B + 8) * 2); S->n16r = (uint16_t *)malloc((B + 8) * 2);
    for (;;) {
        size_t j = (size_t)__sync_fetch_and_add(&nextjob, 1), off, n;
        if (j >= nblocks) break;
        off = j * B; n = off + B <= N ? B : N - off;
        if (!decoding) { if (!blk[j]) blk[j] = (uint8_t *)malloc(n * 7 + 400000); blen_[j] = enc_job(S, off, n, blk[j]); }
        else dec_job(S, instream + boff[j], off, n);
    }
    free(S->sym); free(S->cx); free(S->tmp); free(S->words); free(S->n16t); free(S->n16r); free(S); return NULL;
}
#ifdef _WIN32
static DWORD WINAPI wthread(LPVOID a) { work(a); return 0; }
static void run(int threads) { HANDLE h[256]; int i; nextjob = 0; for (i = 0; i < threads; i++) h[i] = CreateThread(NULL, 0, wthread, NULL, 0, NULL); for (i = 0; i < threads; i++) { WaitForSingleObject(h[i], INFINITE); CloseHandle(h[i]); } }
static double now(void) { LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c); return (double)c.QuadPart / (double)f.QuadPart; }
#define FSEEK _fseeki64
#define FTELL _ftelli64
#else
static void run(int threads) { pthread_t h[256]; int i; nextjob = 0; for (i = 0; i < threads; i++) pthread_create(&h[i], NULL, work, NULL); for (i = 0; i < threads; i++) pthread_join(h[i], NULL); }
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
static uint64_t fnv(const uint8_t *p, size_t n) { uint64_t h = 1469598103934665603ull; while (n--) { h ^= *p++; h *= 1099511628211ull; } return h; }

int main(int argc, char **argv)
{
    size_t nb, rn = 0, sn = 0, total = 0, j, nd = 0, nn = 0; int threads = 1, rep, reps = 3; uint8_t *out; double te = 1e9, td = 1e9;
    if (argc < 6) { fprintf(stderr, "usage: fastdelta4 W target reference|- side|- out|- [threads] [block] [reps]\n"); return 2; }
    W = atoi(argv[1]); Tg = slurp(argv[2], &nb); B = 1 << 20;
    if (strcmp(argv[3], "-")) { Rf = slurp(argv[3], &rn); if (!Rf || rn != nb) { fprintf(stderr, "bad reference\n"); return 1; } }
    if (argc > 6) threads = atoi(argv[6]);
    if (argc > 7) B = (size_t)atoll(argv[7]);
    if (argc > 8) reps = atoi(argv[8]);
    if (!Tg || (W != 16 && W != 32) || threads < 1 || threads > 256) { fprintf(stderr, "bad input\n"); return 1; }
    N = nb / (size_t)(W / 8);
    if (strcmp(argv[4], "-")) { Sd = slurp(argv[4], &sn); if (!Sd || sn != N) { fprintf(stderr, "bad side context\n"); return 1; } }
    nblocks = (N + B - 1) / B; blk = (uint8_t **)calloc(nblocks, sizeof(*blk)); blen_ = (size_t *)calloc(nblocks, sizeof(size_t)); boff = (size_t *)calloc(nblocks + 1, sizeof(size_t));
    Back = (uint8_t *)malloc(nb + 16);
    for (rep = 0; rep < reps + 1; rep++) { double t0; decoding = 0; t0 = now(); run(threads); t0 = now() - t0; if (rep && t0 < te) te = t0; }   /* first pass warms up and allocates */
    for (j = 0; j < nblocks; j++) total += blen_[j];
    out = (uint8_t *)malloc(total + 64 + nblocks * 4 + 64);
    { size_t o = 0; uint64_t n64 = N, b64 = B; memcpy(out + o, "FDL4", 4); o += 4; out[o++] = (uint8_t)W; memcpy(out + o, &n64, 8); o += 8; memcpy(out + o, &b64, 8); o += 8;
      for (j = 0; j < nblocks; j++) { uint32_t l = (uint32_t)blen_[j]; memcpy(out + o, &l, 4); o += 4; }
      for (j = 0; j < nblocks; j++) { boff[j] = o; memcpy(out + o, blk[j], blen_[j]); o += blen_[j]; if (blk[j][0] == 0 || ((blk[j][0] & 0x80) && blk[j][1] == 0)) nd++; if (blk[j][0] & 0x80) nn++; }
      memset(out + o, 0, 16); total = o; }
    instream = out;
    for (rep = 0; rep < reps; rep++) { double t0; memset(Back, 0xAA, nb); decoding = 1; t0 = now(); run(threads); t0 = now() - t0; if (t0 < td) td = t0; }
    if (memcmp(Back, Tg, nb)) { printf("MISMATCH\n"); return 3; }
    if (strcmp(argv[5], "-")) { FILE *f = fopen(argv[5], "wb"); if (f) { fwrite(out, 1, total, f); fclose(f); } }
    printf("bytes=%zu pct=%.2f enc_MBps=%.0f dec_MBps=%.0f delta_blocks=%zu/%zu narrowed_to_16bit=%zu threads=%d hash=%016llx BIT-EXACT\n", total, 100.0 * total / nb, nb / 1e6 / te, nb / 1e6 / td, nd, nblocks, nn, threads, (unsigned long long)fnv(out, total));
#ifdef PROFILE
    { double kk = (double)(reps + 1), v = (double)N / 1e9; printf("ns per value: encode pass1 %.2f, tables+rANS %.2f, copy %.2f | decode rANS %.2f, values %.2f\n", prof_e1 / kk / v, prof_e2 / kk / v, prof_e3 / kk / v, prof_d1 / reps / v, prof_d2 / reps / v); }
#endif
    return 0;
}
