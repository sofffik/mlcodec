/*
 * fastdelta2: fast lossless coder for model checkpoints (lab prototype, Windows threads).
 * The data is cut into independent blocks of B values; each block picks the cheaper of two modes:
 *   DELTA  (needs the previous checkpoint): z = zigzag(ord(target) - ord(reference)) on bit patterns; the bit length L of z is
 *          coded with a static rANS table chosen by the exponent field of the reference weight; the L-1 low bits are raw.
 *   SINGLE (no reference needed): the exponent field of the target is coded with a static rANS table (chosen by an optional
 *          side context byte, e.g. the exponent of another, already decoded tensor); sign and mantissa bits are raw.
 * Tables are sent per block; nothing is learned while coding, blocks decode independently (parallel, random access).
 * Exactly reversible for every bit pattern. The program encodes, decodes from its own bytes and compares everything.
 *   fastdelta2 <W: 16|32> <target> <reference|-> <side.u8|-> <out> [threads=1] [block=1048576]
 * Build: zig cc -O3 -o fastdelta2.exe fastdelta2.c
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define SCALE 12
#define TOT (1 << SCALE)
#define RL (1u << 23)
#define NS 256
#define MAXC 64

typedef struct { uint32_t xmax, rcp, bias; uint16_t cmpl, shift; } Enc;
typedef struct { uint16_t f[NS], c[NS]; uint8_t slot[TOT]; } Dec;
typedef struct { uint32_t hd[MAXC][NS], hs[MAXC][NS]; Enc enc[MAXC][NS]; Dec dec[MAXC]; uint8_t *sym, *cx, *tmp; size_t tmpcap; } Scratch;

static int W; static size_t N, B, nblocks; static const uint8_t *Tg, *Rf, *Sd; static uint8_t *Back;
static uint8_t **blk; static size_t *blen_; static volatile LONG nextjob; static int decoding; static const uint8_t *instream; static size_t *boff;

static inline int64_t ordv(uint32_t u) { return W == 16 ? ((u & 0x8000u) ? -(int64_t)(u & 0x7FFFu) - 1 : (int64_t)u) : ((u & 0x80000000u) ? -(int64_t)(u & 0x7FFFFFFFu) - 1 : (int64_t)u); }
static inline uint32_t unord(int64_t o) { return W == 16 ? (o < 0 ? (uint32_t)((-(o + 1)) | 0x8000) : (uint32_t)o) : (o < 0 ? (uint32_t)((-(o + 1)) | 0x80000000ll) : (uint32_t)o); }
static inline int bl(uint64_t z) { return z ? 64 - __builtin_clzll(z) : 0; }
static inline int efld(uint32_t r) { return W == 16 ? (int)((r >> 7) & 0xFF) : (int)((r >> 23) & 0xFF); }
static inline uint32_t rd(const uint8_t *p, size_t i) { if (W == 16) { uint16_t v; memcpy(&v, p + 2 * i, 2); return v; } else { uint32_t v; memcpy(&v, p + 4 * i, 4); return v; } }
static inline void wr(uint8_t *p, size_t i, uint32_t v) { if (W == 16) { uint16_t x = (uint16_t)v; memcpy(p + 2 * i, &x, 2); } else memcpy(p + 4 * i, &v, 4); }

static void normalise(const uint32_t *h, uint16_t *f)
{
    uint64_t tot = 0; int s; long sum = 0;
    memset(f, 0, NS * sizeof(uint16_t));
    for (s = 0; s < NS; s++) tot += h[s];
    if (!tot) return;
    for (s = 0; s < NS; s++) if (h[s]) { long v = (long)(((uint64_t)h[s] * TOT + tot / 2) / tot); if (v < 1) v = 1; f[s] = (uint16_t)v; sum += v; }
    while (sum != TOT) {
        int best = -1;
        for (s = 0; s < NS; s++) if (f[s] > (sum > TOT ? 1 : 0) && (best < 0 || f[s] > f[best])) best = s;
        if (sum > TOT) { long d = sum - TOT; if (d > f[best] - 1) d = f[best] - 1; f[best] -= (uint16_t)d; sum -= d; }
        else { f[best] += (uint16_t)(TOT - sum); sum = TOT; }
    }
}
static void build(Scratch *S, int c, const uint16_t *f)
{
    int s, cum = 0, q; Dec *d = &S->dec[c];
    memcpy(d->f, f, NS * sizeof(uint16_t));
    for (s = 0; s < NS; s++) {
        Enc *e = &S->enc[c][s]; uint32_t fr = f[s];
        d->c[s] = (uint16_t)cum;
        if (fr) {
            for (q = 0; q < (int)fr; q++) d->slot[cum + q] = (uint8_t)s;
            e->xmax = ((RL >> SCALE) << 8) * fr; e->cmpl = (uint16_t)(TOT - fr);
            if (fr < 2) { e->rcp = ~0u; e->shift = 0; e->bias = (uint32_t)cum + TOT - 1; }
            else { uint32_t sh = 0; while (fr > (1u << sh)) sh++; e->rcp = (uint32_t)(((1ull << (sh + 31)) + fr - 1) / fr); e->shift = (uint16_t)(sh - 1); e->bias = (uint32_t)cum; }
        }
        cum += fr;
    }
}
static inline void put(uint32_t *x, uint8_t **p, const Enc *e)
{
    uint32_t v = *x, q;
    while (v >= e->xmax) { *--(*p) = (uint8_t)v; v >>= 8; }
    q = (uint32_t)(((uint64_t)v * e->rcp) >> 32) >> e->shift;
    *x = v + e->bias + q * e->cmpl;
}
static double cost(uint32_t h[MAXC][NS], int nctx)
{
    double b = 0; int c, s;
    for (c = 0; c < nctx; c++) { uint64_t t = 0; for (s = 0; s < NS; s++) t += h[c][s]; if (!t) continue; for (s = 0; s < NS; s++) if (h[c][s]) b += h[c][s] * log2((double)t / h[c][s]); }
    return b;
}

static size_t enc_block(Scratch *S, size_t off, size_t n, uint8_t *out)
{
    size_t i, o = 0, rawpos = 0; int emin = 255, emax = 0, nctx = 1, nsc = Sd ? MAXC : 1, c, s, mode; uint64_t acc = 0, rawbits = 0; int nb = 0;
    uint8_t *raw = S->tmp; uint16_t f[NS];
    const uint8_t *T = Tg + off * (W / 8), *R = Rf ? Rf + off * (W / 8) : NULL, *X = Sd ? Sd + off : NULL;
    memset(S->hs, 0, sizeof(uint32_t) * NS * nsc);
    if (R) {
        for (i = 0; i < n; i++) { int e = efld(rd(R, i)); if (e < emin) emin = e; if (e > emax) emax = e; }
        nctx = emax - emin + 1; if (nctx > MAXC) nctx = MAXC;
        memset(S->hd, 0, sizeof(uint32_t) * NS * nctx);
        for (i = 0; i < n; i++) {
            uint32_t t = rd(T, i), r = rd(R, i); int64_t d = ordv(t) - ordv(r); uint64_t z = ((uint64_t)d << 1) ^ (uint64_t)(d >> 63);
            int L = bl(z), e = efld(r) - emin; if (e >= MAXC) e = MAXC - 1;
            S->sym[i] = (uint8_t)L; S->cx[i] = (uint8_t)e; S->hd[e][L]++; rawbits += L > 1 ? L - 1 : 0;
            S->hs[X ? (X[i] & (MAXC - 1)) : 0][efld(t)]++;
        }
        mode = cost(S->hd, nctx) + (double)rawbits <= cost(S->hs, nsc) + (double)n * (W - 8) ? 0 : 1;
    } else { for (i = 0; i < n; i++) S->hs[X ? (X[i] & (MAXC - 1)) : 0][efld(rd(T, i))]++; mode = 1; }
    out[o++] = (uint8_t)mode; out[o++] = (uint8_t)emin;
    if (mode == 1) { nctx = nsc; for (i = 0; i < n; i++) { S->sym[i] = (uint8_t)efld(rd(T, i)); S->cx[i] = X ? (uint8_t)(X[i] & (MAXC - 1)) : 0; } }
    out[o++] = (uint8_t)nctx;
    for (c = 0; c < nctx; c++) {
        uint16_t k = 0; size_t kp = o; o += 2;
        normalise(mode ? S->hs[c] : S->hd[c], f); build(S, c, f);
        for (s = 0; s < NS; s++) if (f[s]) { out[o++] = (uint8_t)s; memcpy(out + o, &f[s], 2); o += 2; k++; }
        memcpy(out + kp, &k, 2);
    }
    /* raw bits, forward */
    if (mode == 0) {
        for (i = 0; i < n; i++) {
            int L = S->sym[i];
            if (L > 1) {
                uint32_t t = rd(T, i), r = rd(R, i); int64_t d = ordv(t) - ordv(r); uint64_t z = ((uint64_t)d << 1) ^ (uint64_t)(d >> 63);
                acc |= (z & ((1ull << (L - 1)) - 1)) << nb; nb += L - 1;
                while (nb >= 8) { raw[rawpos++] = (uint8_t)acc; acc >>= 8; nb -= 8; }
            }
        }
    } else {
        int k = W - 9; uint32_t mm = (1u << k) - 1;
        for (i = 0; i < n; i++) {
            uint32_t t = rd(T, i); uint64_t v = ((uint64_t)(t & mm) << 1) | (t >> (W - 1));
            acc |= v << nb; nb += k + 1;
            while (nb >= 8) { raw[rawpos++] = (uint8_t)acc; acc >>= 8; nb -= 8; }
        }
    }
    if (nb) raw[rawpos++] = (uint8_t)acc;
    /* rANS, two interleaved states, symbols in reverse, bytes written backwards from the end of tmp */
    {
        uint8_t *p = S->tmp + S->tmpcap; uint32_t x[2] = { RL, RL }; uint32_t len;
        for (i = n; i-- > 0;) put(&x[i & 1], &p, &S->enc[S->cx[i]][S->sym[i]]);
        p -= 4; memcpy(p, &x[1], 4); p -= 4; memcpy(p, &x[0], 4);
        len = (uint32_t)(S->tmp + S->tmpcap - p);
        memcpy(out + o, &len, 4); o += 4; memcpy(out + o, p, len); o += len;
    }
    memcpy(out + o, raw, rawpos); o += rawpos;
    return o;
}

static void dec_block(Scratch *S, const uint8_t *in, size_t off, size_t n)
{
    size_t i, o = 0, rp = 0; int mode = in[o++], emin = in[o++], nctx = in[o++], c, s; uint32_t len, x[2]; const uint8_t *p, *raw; uint64_t acc = 0; int nb = 0;
    const uint8_t *R = Rf ? Rf + off * (W / 8) : NULL, *X = Sd ? Sd + off : NULL; uint8_t *T = Back + off * (W / 8); uint16_t f[NS];
    for (c = 0; c < nctx; c++) {
        uint16_t k; int j; memcpy(&k, in + o, 2); o += 2; memset(f, 0, sizeof(f));
        for (j = 0; j < k; j++) { s = in[o++]; memcpy(&f[s], in + o, 2); o += 2; }
        { int cum = 0, q; Dec *d = &S->dec[c]; memcpy(d->f, f, sizeof(f)); for (s = 0; s < NS; s++) { d->c[s] = (uint16_t)cum; for (q = 0; q < f[s]; q++) d->slot[cum + q] = (uint8_t)s; cum += f[s]; } }
    }
    memcpy(&len, in + o, 4); o += 4; p = in + o; raw = p + len;
    memcpy(&x[0], p, 4); memcpy(&x[1], p + 4, 4); p += 8;
    if (mode == 0) {
        for (i = 0; i < n; i++) {
            uint32_t r = rd(R, i), m, xx = x[i & 1]; int e = efld(r) - emin, L; const Dec *t; uint64_t z; int64_t d;
            if (e >= MAXC) e = MAXC - 1;
            t = &S->dec[e]; m = xx & (TOT - 1); L = t->slot[m]; xx = t->f[L] * (xx >> SCALE) + m - t->c[L];
            while (xx < RL) xx = (xx << 8) | *p++;
            x[i & 1] = xx;
            if (L > 1) { int need = L - 1; while (nb < need) { acc |= (uint64_t)raw[rp++] << nb; nb += 8; } z = (acc & ((1ull << need) - 1)) | (1ull << need); acc >>= need; nb -= need; }
            else z = (uint64_t)L;
            d = (int64_t)(z >> 1) ^ -(int64_t)(z & 1);
            wr(T, i, unord(ordv(r) + d));
        }
    } else {
        int k = W - 9; uint64_t km = (1ull << (k + 1)) - 1;
        for (i = 0; i < n; i++) {
            uint32_t m, xx = x[i & 1]; const Dec *t = &S->dec[X ? (X[i] & (MAXC - 1)) : 0]; int e; uint64_t v;
            m = xx & (TOT - 1); e = t->slot[m]; xx = t->f[e] * (xx >> SCALE) + m - t->c[e];
            while (xx < RL) xx = (xx << 8) | *p++;
            x[i & 1] = xx;
            while (nb < k + 1) { acc |= (uint64_t)raw[rp++] << nb; nb += 8; }
            v = acc & km; acc >>= (k + 1); nb -= k + 1;
            wr(T, i, (uint32_t)((v & 1) << (W - 1)) | ((uint32_t)e << k) | (uint32_t)(v >> 1));
        }
    }
}

static DWORD WINAPI worker(LPVOID arg)
{
    Scratch *S = (Scratch *)calloc(1, sizeof(Scratch)); (void)arg;
    S->sym = (uint8_t *)malloc(B + 16); S->cx = (uint8_t *)malloc(B + 16); S->tmpcap = B * 7 + 65536; S->tmp = (uint8_t *)malloc(S->tmpcap);
    for (;;) {
        size_t j = (size_t)(InterlockedIncrement(&nextjob) - 1), off, n;
        if (j >= nblocks) break;
        off = j * B; n = off + B <= N ? B : N - off;
        if (!decoding) { uint8_t *o = (uint8_t *)malloc(n * 6 + 300000); blen_[j] = enc_block(S, off, n, o); blk[j] = o; }
        else dec_block(S, instream + boff[j], off, n);
    }
    free(S->sym); free(S->cx); free(S->tmp); free(S); return 0;
}
static void run(int threads)
{
    HANDLE h[64]; int i; nextjob = 0;
    for (i = 0; i < threads; i++) h[i] = CreateThread(NULL, 0, worker, NULL, 0, NULL);
    WaitForMultipleObjects((DWORD)threads, h, TRUE, INFINITE);
    for (i = 0; i < threads; i++) CloseHandle(h[i]);
}
static uint8_t *slurp(const char *fn, size_t *n)
{
    FILE *f = fopen(fn, "rb"); uint8_t *b; long long sz;
    if (!f) return NULL;
    _fseeki64(f, 0, SEEK_END); sz = _ftelli64(f); _fseeki64(f, 0, SEEK_SET);
    b = (uint8_t *)malloc((size_t)sz + 16); if (b && fread(b, 1, (size_t)sz, f) != (size_t)sz) { free(b); b = NULL; }
    fclose(f); *n = (size_t)sz; return b;
}
static double now(void) { LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c); return (double)c.QuadPart / (double)f.QuadPart; }

int main(int argc, char **argv)
{
    size_t nb, rn = 0, sn = 0, total = 0, j, nd = 0; int threads = 1, rep; uint8_t *out; double te = 1e9, td = 1e9;
    if (argc < 6) { fprintf(stderr, "usage: fastdelta2 W target reference|- side|- out [threads] [block]\n"); return 2; }
    W = atoi(argv[1]); Tg = slurp(argv[2], &nb); B = 1 << 20;
    if (strcmp(argv[3], "-")) { Rf = slurp(argv[3], &rn); if (!Rf || rn != nb) { fprintf(stderr, "bad reference\n"); return 1; } }
    if (argc > 6) threads = atoi(argv[6]); if (argc > 7) B = (size_t)atoll(argv[7]);
    if (!Tg || (W != 16 && W != 32) || threads < 1 || threads > 64) { fprintf(stderr, "bad input\n"); return 1; }
    N = nb / (W / 8);
    if (strcmp(argv[4], "-")) { Sd = slurp(argv[4], &sn); if (!Sd || sn != N) { fprintf(stderr, "bad side context\n"); return 1; } }
    nblocks = (N + B - 1) / B; blk = (uint8_t **)calloc(nblocks, sizeof(*blk)); blen_ = (size_t *)calloc(nblocks, sizeof(size_t)); boff = (size_t *)calloc(nblocks + 1, sizeof(size_t));
    Back = (uint8_t *)malloc(nb + 16);
    for (rep = 0; rep < 3; rep++) {
        double t0;
        for (j = 0; j < nblocks; j++) { free(blk[j]); blk[j] = NULL; }
        decoding = 0; t0 = now(); run(threads); t0 = now() - t0; if (t0 < te) te = t0;
    }
    for (j = 0; j < nblocks; j++) total += blen_[j];
    out = (uint8_t *)malloc(total + 16 + nblocks * 4 + 64);
    { size_t o = 0; uint64_t n64 = N, b64 = B; memcpy(out + o, "FDL2", 4); o += 4; out[o++] = (uint8_t)W; memcpy(out + o, &n64, 8); o += 8; memcpy(out + o, &b64, 8); o += 8;
      for (j = 0; j < nblocks; j++) { uint32_t l = (uint32_t)blen_[j]; memcpy(out + o, &l, 4); o += 4; }
      for (j = 0; j < nblocks; j++) { boff[j] = o; memcpy(out + o, blk[j], blen_[j]); o += blen_[j]; if (blk[j][0] == 0) nd++; }
      total = o; }
    instream = out;
    for (rep = 0; rep < 3; rep++) { double t0; memset(Back, 0xAA, nb); decoding = 1; t0 = now(); run(threads); t0 = now() - t0; if (t0 < td) td = t0; }
    if (memcmp(Back, Tg, nb)) { printf("MISMATCH\n"); return 3; }
    { FILE *f = fopen(argv[5], "wb"); if (f) { fwrite(out, 1, total, f); fclose(f); } }
    printf("bytes=%zu pct=%.2f enc_MBps=%.0f dec_MBps=%.0f delta_blocks=%zu/%zu threads=%d BIT-EXACT\n", total, 100.0 * total / nb, nb / 1e6 / te, nb / 1e6 / td, nd, nblocks, threads);
    return 0;
}
