/*
 * dcxa: lab prototype, lossless coder for multichannel integer streams (audio, sensor arrays).
 * dcx context-coded range coder + a backward-adaptive linear predictor that uses each channel's own past
 * and the samples of "graph neighbour" channels. No side information except the neighbour table.
 *
 *   dcxa <in.i32> <T> <C> <K> <G> <nb.i32|-> <B> <out.dcxa>
 *     in.i32  raw little-endian int32, interleaved [T][C]
 *     K       own-channel taps, G neighbours per channel (table [C][G], -1 = none), B block length (samples)
 * The program encodes, writes the stream, decodes it again from the bytes and compares every sample.
 * Build: zig cc -O2 -ffp-contract=off -o dcxa.exe dcxa.c
 */
#include <stdio.h>
#include <math.h>
#include <time.h>
#include "dcxa_core.h"

#define MAXN 96

static int qlog(uint64_t v)
{
    int b = dcx_bitlen(v);
    if (b < 2) return b;
    return 2 * b - 2 + (int)((v >> (b - 2)) & 1);
}
static inline int ctx_of(int64_t act, int64_t eL, int64_t eU)
{
    int ab = dcx_mini(qlog((uint64_t)act), DCX_NA - 1);
    int nb = dcx_mini((dcx_bitlen((uint64_t)dcx_abs(eL)) + dcx_bitlen((uint64_t)dcx_abs(eU))) / 2, DCX_NN - 1);
    return (ab * DCX_NN + nb) * 2;
}

/* solve (A + lam I) w = b by Cholesky; A is n*n symmetric (full storage). returns 0 on success */
static int solve(const double *A, const double *b, int n, double *w)
{
    static double L[MAXN * MAXN];
    double y[MAXN], tr = 0, lam, s;
    int i, j, k;
    for (i = 0; i < n; i++) tr += A[i * n + i];
    lam = 1e-9 * tr / n + 1e-30;
    for (i = 0; i < n; i++)
        for (j = 0; j <= i; j++) {
            s = A[i * n + j] + (i == j ? lam : 0.0);
            for (k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
            if (i == j) { if (!(s > 0.0)) return -1; L[i * n + i] = sqrt(s); }
            else L[i * n + j] = s / L[j * n + j];
        }
    for (i = 0; i < n; i++) { s = b[i]; for (k = 0; k < i; k++) s -= L[i * n + k] * y[k]; y[i] = s / L[i * n + i]; }
    for (i = n - 1; i >= 0; i--) { s = y[i]; for (k = i + 1; k < n; k++) s -= L[k * n + i] * w[k]; w[i] = s / L[i * n + i]; }
    for (i = 0; i < n; i++) if (!isfinite(w[i])) return -1;
    return 0;
}

static long nfail = 0;
typedef struct Cfg { int T, C, K, G, B, flt; const int32_t *nb; } Cfg;

/* float mode: samples are float32 bit patterns; ord() is a monotone bijection to integers */
static inline int64_t ord(int32_t b) { uint32_t u = (uint32_t)b; return u & 0x80000000u ? -(int64_t)(u & 0x7FFFFFFFu) - 1 : (int64_t)u; }
static inline int32_t unord(int64_t o) { return o < 0 ? (int32_t)((uint32_t)(-(o + 1)) | 0x80000000u) : (int32_t)(uint32_t)o; }
static inline double val(int32_t b, int flt) { float v; if (!flt) return (double)b; memcpy(&v, &b, 4); return (double)v; }

/* enc=1: X holds the data, bytes appended to out. enc=0: X is filled from the stream. */
static int run(const Cfg *g, int32_t *X, DcxBuf *out, const uint8_t *in, size_t inlen, const int enc)
{
    const int T = g->T, C = g->C, K = g->K, G = g->G, B = g->B, n = K + 2 * G + 1;
    double *W = (double *)calloc((size_t)C * n, sizeof(double));
    double *A = (double *)calloc((size_t)C * n * n, sizeof(double));
    double *Bv = (double *)calloc((size_t)C * n, sizeof(double));
    int64_t *act = (int64_t *)calloc(C, sizeof(int64_t));
    int64_t *Ep = (int64_t *)calloc(C, sizeof(int64_t)), *Ec = (int64_t *)calloc(C, sizeof(int64_t)), *tmp;
    DcxModel *m = (DcxModel *)malloc(sizeof(DcxModel));
    DcxCoder cd;
    double f[MAXN], wn[MAXN], s, *w, *a, *bv;
    int t, c, i, j, k, q;
    int64_t p, e, eL, x;

    if (!W || !A || !Bv || !act || !Ep || !Ec || !m || n > MAXN) return -1;
    for (c = 0; c < C; c++) W[(size_t)c * n] = 1.0;          /* start: previous sample */
    dcx_model_init(m);
    if (enc) dcx_enc_init(&cd, out); else dcx_dec_init(&cd, in, inlen);

    for (t = 0; t < T; t++) {
        for (c = 0; c < C; c++) {
            for (i = 0; i < K; i++) f[i] = t - 1 - i >= 0 ? val(X[(size_t)(t - 1 - i) * C + c], g->flt) : 0.0;
            for (j = 0; j < G; j++) {
                q = g->nb ? g->nb[c * G + j] : -1;
                if (q < 0 || q >= C || q == c) { f[K + 2 * j] = 0.0; f[K + 2 * j + 1] = 0.0; continue; }
                k = q < c ? t : t - 1;                       /* newest sample of that channel already coded */
                f[K + 2 * j]     = k >= 0 ? val(X[(size_t)k * C + q], g->flt) : 0.0;
                f[K + 2 * j + 1] = k >= 1 ? val(X[(size_t)(k - 1) * C + q], g->flt) : 0.0;
            }
            f[n - 1] = g->flt ? 1.0 : 256.0;
            w = W + (size_t)c * n;
            s = 0.0;
            for (i = 0; i < n; i++) s += w[i] * f[i];
            if (g->flt) {
                float pf;
                if (!(s < 3e38 && s > -3e38)) s = 0.0;
                pf = (float)s;
                memcpy(&k, &pf, 4);
                p = ord((int32_t)k);
            } else {
                if (s > 2147483647.0) s = 2147483647.0;
                if (s < -2147483648.0) s = -2147483648.0;
                p = (int64_t)llround(s);
            }
            eL = c > 0 ? Ec[c - 1] : 0;
            if (enc) {
                x = g->flt ? ord(X[(size_t)t * C + c]) : X[(size_t)t * C + c];
                e = dcx_code_pixel(&cd, m, x - p, eL, Ep[c], ctx_of(act[c], eL, Ep[c]), 1);
            } else {
                e = dcx_code_pixel(&cd, m, 0, eL, Ep[c], ctx_of(act[c], eL, Ep[c]), 0);
                x = p + e;
                X[(size_t)t * C + c] = g->flt ? unord(x) : (int32_t)x;
            }
            x = (int64_t)0;                                   /* x reused below as the target value */
            Ec[c] = e;
            act[c] += dcx_abs(e) - (act[c] >> 3);
            a = A + (size_t)c * n * n; bv = Bv + (size_t)c * n;
            {
                const double tv = val(X[(size_t)t * C + c], g->flt);
                for (i = 0; i < n; i++) {
                    const double fi = f[i];
                    double *ai = a + (size_t)i * n;
                    for (j = 0; j <= i; j++) ai[j] += fi * f[j];
                    bv[i] += fi * tv;
                }
            }
        }
        tmp = Ep; Ep = Ec; Ec = tmp;
        if ((t + 1) % B == 0) {
            for (c = 0; c < C; c++) {
                a = A + (size_t)c * n * n; bv = Bv + (size_t)c * n;
                for (i = 0; i < n; i++) for (j = i + 1; j < n; j++) a[i * n + j] = a[j * n + i];
                if (solve(a, bv, n, wn) == 0) memcpy(W + (size_t)c * n, wn, n * sizeof(double)); else nfail++;
                for (i = 0; i < n * n; i++) a[i] *= 0.5;      /* keep half of the history */
                for (i = 0; i < n; i++) bv[i] *= 0.5;
            }
        }
    }
    if (enc) dcx_enc_flush(&cd);
    free(W); free(A); free(Bv); free(act); free(Ep); free(Ec); free(m);
    return enc && out->err ? -1 : 0;
}

int main(int argc, char **argv)
{
    Cfg g; FILE *f; int32_t *X, *Y, *nb = NULL; DcxBuf out; size_t N, side = 0; clock_t t0, t1, t2; size_t i;
    if (argc < 9) { fprintf(stderr, "usage: dcxa in.i32 T C K G nb.i32|- B out\n"); return 2; }
    g.T = atoi(argv[2]); g.C = atoi(argv[3]); g.K = atoi(argv[4]); g.G = atoi(argv[5]); g.B = atoi(argv[7]);
    g.flt = argc > 9 && argv[9][0] == 'f';
    N = (size_t)g.T * g.C;
    X = (int32_t *)malloc(N * 4); Y = (int32_t *)calloc(N, 4);
    f = fopen(argv[1], "rb"); if (!f || !X || !Y || fread(X, 4, N, f) != N) { fprintf(stderr, "read failed\n"); return 1; } fclose(f);
    if (g.G > 0 && argv[6][0] != '-') {
        nb = (int32_t *)malloc((size_t)g.C * g.G * 4);
        f = fopen(argv[6], "rb"); if (!f || fread(nb, 4, (size_t)g.C * g.G, f) != (size_t)g.C * g.G) { fprintf(stderr, "nb read failed\n"); return 1; } fclose(f);
        side = (size_t)g.C * g.G * 2;                         /* 16 bits per edge would do */
    }
    g.nb = nb;
    memset(&out, 0, sizeof(out));
    t0 = clock();
    if (run(&g, X, &out, NULL, 0, 1) < 0) { fprintf(stderr, "encode failed\n"); return 1; }
    t1 = clock();
    f = fopen(argv[8], "wb"); fwrite(out.d, 1, out.n, f); fclose(f);
    if (run(&g, Y, NULL, out.d, out.n, 0) < 0) { fprintf(stderr, "decode failed\n"); return 1; }
    t2 = clock();
    for (i = 0; i < N; i++) if (X[i] != Y[i]) { printf("MISMATCH at %zu\n", i); return 3; }
    fprintf(stderr, "solve failures: %ld (of %ld)\n", nfail, (long)(2L * g.C * (g.T / g.B)));
    printf("bytes=%zu side=%zu bits/sample=%.4f enc_s=%.1f dec_s=%.1f BIT-EXACT\n", out.n + side, side,
           8.0 * (out.n + side) / N, (double)(t1 - t0) / CLOCKS_PER_SEC, (double)(t2 - t1) / CLOCKS_PER_SEC);
    return 0;
}
