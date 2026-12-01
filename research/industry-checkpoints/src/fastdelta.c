/*
 * fastdelta: lab prototype of a FAST lossless coder for a checkpoint given the previous checkpoint.
 * Per layer, two passes: (1) residual z = zigzag(ord(target) - ord(reference)) on bit patterns, its bit length L, and a
 * context = exponent field of the reference weight; count (context, L). (2) code L with a static rANS table per context
 * (tables are sent in the stream; nothing is learned while coding), and the L-1 low bits of z as raw bits.
 * Exactly reversible for every bit pattern. Single thread. The program encodes, decodes from its own bytes and compares.
 *   fastdelta <W: 16|32> <target> <reference> <tensors.txt|-> <out>
 * Build: zig cc -O3 -o fastdelta.exe fastdelta.c
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define SCALE 12
#define TOT (1 << SCALE)
#define RL (1u << 23)
#define MAXS 36
#define MAXC 64

typedef struct { uint16_t f[MAXS], c[MAXS]; uint8_t slot[TOT]; int used; } Tab;

static inline int64_t ordv(uint32_t u, int W)
{
    if (W == 16) return (u & 0x8000u) ? -(int64_t)(u & 0x7FFFu) - 1 : (int64_t)u;
    return (u & 0x80000000u) ? -(int64_t)(u & 0x7FFFFFFFu) - 1 : (int64_t)u;
}
static inline uint32_t unord(int64_t o, int W)
{
    if (W == 16) return o < 0 ? (uint32_t)((-(o + 1)) | 0x8000) : (uint32_t)o;
    return o < 0 ? (uint32_t)((-(o + 1)) | 0x80000000ll) : (uint32_t)o;
}
static inline int blen(uint64_t z) { return z ? 64 - __builtin_clzll(z) : 0; }
static inline int expf(uint32_t r, int W) { return W == 16 ? (int)((r >> 7) & 0xFF) : (int)((r >> 23) & 0xFF); }
static inline uint32_t rd(const uint8_t *p, size_t i, int W) { if (W == 16) { uint16_t v; memcpy(&v, p + 2 * i, 2); return v; } else { uint32_t v; memcpy(&v, p + 4 * i, 4); return v; } }
static inline void wr(uint8_t *p, size_t i, int W, uint32_t v) { if (W == 16) { uint16_t x = (uint16_t)v; memcpy(p + 2 * i, &x, 2); } else memcpy(p + 4 * i, &v, 4); }

static void normalise(const uint32_t *h, Tab *t)
{
    uint64_t tot = 0; int s, big = -1; long sum = 0;
    memset(t, 0, sizeof(*t));
    for (s = 0; s < MAXS; s++) tot += h[s];
    if (!tot) return;
    t->used = 1;
    for (s = 0; s < MAXS; s++) if (h[s]) {
        long f = (long)(((uint64_t)h[s] * TOT + tot / 2) / tot); if (f < 1) f = 1;
        t->f[s] = (uint16_t)f; sum += f; if (big < 0 || h[s] > h[big]) big = s;
    }
    while (sum != TOT) {                                   /* give or take from the largest symbols */
        int best = -1;
        for (s = 0; s < MAXS; s++) if (t->f[s] > (sum > TOT ? 1 : 0) && (best < 0 || t->f[s] > t->f[best])) best = s;
        if (sum > TOT) { long d = sum - TOT; if (d > t->f[best] - 1) d = t->f[best] - 1; t->f[best] -= (uint16_t)d; sum -= d; }
        else { t->f[best] += (uint16_t)(TOT - sum); sum = TOT; }
    }
    { int c = 0, i; for (s = 0; s < MAXS; s++) { t->c[s] = (uint16_t)c; for (i = 0; i < t->f[s]; i++) t->slot[c + i] = (uint8_t)s; c += t->f[s]; } }
}

static size_t encode(int W, const uint8_t *T, const uint8_t *R, const size_t *cnt, int nt, uint8_t *out, uint8_t *sym, uint8_t *cx, uint8_t *tmp, size_t tmpcap)
{
    size_t off = 0, o = 0; int ti;
    static Tab tab[MAXC]; static uint32_t hist[MAXC][MAXS];
    for (ti = 0; ti < nt; ti++) {
        size_t n = cnt[ti], i; int emin = 255, emax = 0, nctx, c, s;
        uint8_t *raw; size_t rawpos = 0; uint64_t acc = 0; int nb = 0;
        for (i = 0; i < n; i++) { int e = expf(rd(R, off + i, W), W); if (e < emin) emin = e; if (e > emax) emax = e; }
        if (!n) { emin = emax = 0; }
        nctx = emax - emin + 1; if (nctx > MAXC) nctx = MAXC;
        memset(hist, 0, sizeof(hist));
        raw = tmp;                                           /* raw bits go to the front of tmp, rANS bytes to its end */
        for (i = 0; i < n; i++) {
            uint32_t t = rd(T, off + i, W), r = rd(R, off + i, W);
            int64_t d = ordv(t, W) - ordv(r, W); uint64_t z = ((uint64_t)d << 1) ^ (uint64_t)(d >> 63);
            int L = blen(z), e = expf(r, W) - emin; if (e >= MAXC) e = MAXC - 1;
            sym[i] = (uint8_t)L; cx[i] = (uint8_t)e; hist[e][L]++;
            if (L > 1) {
                acc |= (z & ((1ull << (L - 1)) - 1)) << nb; nb += L - 1;
                while (nb >= 8) { raw[rawpos++] = (uint8_t)acc; acc >>= 8; nb -= 8; }
            }
        }
        if (nb) raw[rawpos++] = (uint8_t)acc;
        for (c = 0; c < nctx; c++) normalise(hist[c], &tab[c]);
        /* header */
        memcpy(out + o, &n, 8); o += 8; out[o++] = (uint8_t)emin; out[o++] = (uint8_t)nctx;
        for (c = 0; c < nctx; c++) {
            int k = 0; size_t kp = o++;
            for (s = 0; s < MAXS; s++) if (tab[c].f[s]) { out[o++] = (uint8_t)s; memcpy(out + o, &tab[c].f[s], 2); o += 2; k++; }
            out[kp] = (uint8_t)k;
        }
        /* rANS, symbols in reverse, bytes written backwards from the end of tmp */
        {
            uint8_t *p = tmp + tmpcap; uint32_t x = RL; size_t len;
            for (i = n; i-- > 0;) {
                const Tab *t = &tab[cx[i]]; uint32_t f = t->f[sym[i]], cm = t->c[sym[i]], xmax = ((RL >> SCALE) << 8) * f;
                while (x >= xmax) { *--p = (uint8_t)x; x >>= 8; }
                x = ((x / f) << SCALE) + (x % f) + cm;
            }
            p -= 4; memcpy(p, &x, 4);
            len = (size_t)(tmp + tmpcap - p);
            memcpy(out + o, &len, 8); o += 8; memcpy(out + o, p, len); o += len;
        }
        memcpy(out + o, &rawpos, 8); o += 8; memcpy(out + o, raw, rawpos); o += rawpos;
        off += n;
    }
    return o;
}

static int decode(int W, const uint8_t *in, const uint8_t *R, int nt, uint8_t *T)
{
    size_t off = 0, o = 0; int ti; static Tab tab[MAXC];
    for (ti = 0; ti < nt; ti++) {
        size_t n, i, len, rawlen; int emin, nctx, c, s; const uint8_t *p, *raw; uint32_t x; uint64_t acc = 0; int nb = 0; size_t rp = 0;
        memcpy(&n, in + o, 8); o += 8; emin = in[o++]; nctx = in[o++];
        for (c = 0; c < nctx; c++) {
            int k = in[o++], j, cum = 0, q; memset(&tab[c], 0, sizeof(Tab));
            for (j = 0; j < k; j++) { s = in[o++]; memcpy(&tab[c].f[s], in + o, 2); o += 2; }
            for (s = 0; s < MAXS; s++) { tab[c].c[s] = (uint16_t)cum; for (q = 0; q < tab[c].f[s]; q++) tab[c].slot[cum + q] = (uint8_t)s; cum += tab[c].f[s]; }
        }
        memcpy(&len, in + o, 8); o += 8; p = in + o; o += len;
        memcpy(&rawlen, in + o, 8); o += 8; raw = in + o; o += rawlen;
        memcpy(&x, p, 4); p += 4;
        for (i = 0; i < n; i++) {
            uint32_t r = rd(R, off + i, W); int e = expf(r, W) - emin, L; const Tab *t; uint32_t m; uint64_t z; int64_t d;
            if (e >= MAXC) e = MAXC - 1;
            t = &tab[e]; m = x & (TOT - 1); L = t->slot[m];
            x = t->f[L] * (x >> SCALE) + m - t->c[L];
            while (x < RL) x = (x << 8) | *p++;
            if (L > 1) {
                int need = L - 1;
                while (nb < need) { acc |= (uint64_t)raw[rp++] << nb; nb += 8; }
                z = (acc & ((1ull << need) - 1)) | (1ull << need); acc >>= need; nb -= need;
            } else z = (uint64_t)L;
            d = (int64_t)(z >> 1) ^ -(int64_t)(z & 1);
            wr(T, off + i, W, unord(ordv(r, W) + d, W));
        }
        (void)rawlen; off += n;
    }
    return 0;
}

static uint8_t *slurp(const char *fn, size_t *n)
{
    FILE *f = fopen(fn, "rb"); uint8_t *b; long sz;
    if (!f) return NULL;
    fseek(f, 0, SEEK_END); sz = ftell(f); fseek(f, 0, SEEK_SET);
    b = (uint8_t *)malloc((size_t)sz + 16); if (b && fread(b, 1, (size_t)sz, f) != (size_t)sz) { free(b); b = NULL; }
    fclose(f); *n = (size_t)sz; return b;
}
static double now(void) { struct timespec ts; timespec_get(&ts, TIME_UTC); return ts.tv_sec + ts.tv_nsec * 1e-9; }

int main(int argc, char **argv)
{
    int W, nt = 0, rep; size_t nb, rn, N, cnt[4096], maxn = 0, osz = 0, i; uint8_t *T, *R, *out, *sym, *cx, *tmp, *back; double te = 1e9, td = 1e9;
    if (argc < 6) { fprintf(stderr, "usage: fastdelta W target reference tensors|- out\n"); return 2; }
    W = atoi(argv[1]); T = slurp(argv[2], &nb); R = slurp(argv[3], &rn);
    if (!T || !R || nb != rn || (W != 16 && W != 32)) { fprintf(stderr, "bad input\n"); return 1; }
    N = nb / (W / 8);
    if (argv[4][0] == '-' && !argv[4][1]) { cnt[0] = N; nt = 1; }
    else { FILE *f = fopen(argv[4], "r"); unsigned long long a, b; size_t tot = 0; if (!f) return 1; while (nt < 4096 && fscanf(f, "%llu %llu", &a, &b) == 2) { cnt[nt++] = (size_t)a; tot += (size_t)a; } fclose(f); if (tot != N) { fprintf(stderr, "tensor table does not match\n"); return 1; } }
    for (i = 0; i < (size_t)nt; i++) if (cnt[i] > maxn) maxn = cnt[i];
    out = (uint8_t *)malloc(nb + nb / 2 + (size_t)nt * 8192 + 65536); sym = (uint8_t *)malloc(maxn + 1); cx = (uint8_t *)malloc(maxn + 1);
    tmp = (uint8_t *)malloc(maxn * 10 + 65536); back = (uint8_t *)malloc(nb + 16);
    if (!out || !sym || !cx || !tmp || !back) return 1;
    for (rep = 0; rep < 3; rep++) {
        double t0 = now(); osz = encode(W, T, R, cnt, nt, out, sym, cx, tmp, maxn * 10 + 65536); t0 = now() - t0; if (t0 < te) te = t0;
        t0 = now(); decode(W, out, R, nt, back); t0 = now() - t0; if (t0 < td) td = t0;
    }
    if (memcmp(back, T, nb)) { printf("MISMATCH\n"); return 3; }
    { FILE *f = fopen(argv[5], "wb"); if (f) { fwrite(out, 1, osz, f); fclose(f); } }
    printf("bytes=%zu enc_MBps=%.1f dec_MBps=%.1f BIT-EXACT\n", osz, nb / 1e6 / te, nb / 1e6 / td);
    return 0;
}
