/*
 * chg: lossless coder for many-channel integer recordings (brain probes, EEG, microphone arrays).
 *
 * The lab prototype (research/labs/audiolab/src/dcxa.c in the labs archive) made fast enough to state a real-time
 * factor, with the same model:
 *   - per channel a backward-adaptive least-squares predictor over its own K past samples and G "graph neighbour"
 *     channels (their newest sample and the one before), re-solved every B samples from running sums;
 *   - the residual coded by the dcx context-coded range coder (dcxa_core.h), context from the channel's recent
 *     residual size and the residuals of the channel before it and of the previous sample.
 * What is new here:
 *   - the channels are cut into contiguous GROUPS; a channel's neighbours come from its own group only, and every
 *     group is a stream of its own. Groups are coded on threads with no delay between them (a group needs nothing
 *     from another), so this is parallel in a live recording too, not only on a file;
 *   - the neighbour graph is found by the encoder itself (largest correlation of first differences among the up to
 *     WIN channels before it in the group, on the first samples) and written into the stream: one byte per edge;
 *   - the prediction is summed in four fixed partial sums; the running sums are updated every U-th sample;
 *   - every channel is first reduced to whole levels: (sample - offset) / divisor, the divisor being the common
 *     divisor of the channel's differences (12 on Open Ephys recordings of a 10-bit probe, 1 where there is none);
 *   - or, when a channel uses under 80 % of the values between its smallest and largest sample, to RANKS in its own
 *     sorted list of distinct values (the list is stored). Allen Institute Neuropixels files hold white-ish samples
 *     on such sparse sets: a predictor spreads them over every integer, ranks bring them back (run C3: 8.05 -> 5.84
 *     bits a sample on one recording, 8.75 -> 3.99 on an LFP band).
 * All arithmetic that the decoder must repeat is plain IEEE double in a fixed order: build with -ffp-contract=off
 * and no fast-math. Copyright (c) 2026 Sofia Budman.
 *
 *   chg bench <in.raw> <C> <16|32> [K G B groups threads U]     encode + decode in memory, verify, print sizes and times
 *   chg enc   <in.raw> <C> <16|32> <out.chg> [K G B groups threads U]
 *   chg dec   <in.chg> <out.raw> [threads]
 * in.raw: little-endian int16 or int32, interleaved [T][C] (the layout of SpikeGLX / Open Ephys .bin files).
 * Build: cc -O3 -ffp-contract=off -pthread -o chg chg.c -lm
 */
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <time.h>
#include "dcxa_core.h"

#define MAXN 96
#define WIN 32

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

/* solve (A + lam I) w = b by Cholesky; A is n*n symmetric (lower triangle filled). 0 on success */
static int solve(const double *A, const double *b, int n, double *w, double *L)
{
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

typedef struct Cfg { size_t T; int C, K, G, B, U; const uint8_t *nb; } Cfg;   /* nb[c * G + j]: neighbour is channel c - nb (0 = none) */

/* one group of channels [c0, c1). enc=1: X holds the data, bytes appended to out. enc=0: X is filled from the stream. */
static int run(const Cfg *g, int c0, int c1, int32_t *X, DcxBuf *out, const uint8_t *in, size_t inlen, const int enc)
{
    const int C = g->C, K = g->K, G = g->G, B = g->B, U = g->U, n = K + 2 * G + 1, CG = c1 - c0, np = (n + 3) & ~3;   /* np: n rounded up to four */
    const size_t T = g->T;
    double *W = calloc((size_t)CG * n, sizeof(double)), *A = calloc((size_t)CG * np * np, sizeof(double)), *Bv = calloc((size_t)CG * n, sizeof(double)), *As = malloc(sizeof(double) * MAXN * MAXN);
    double *L = malloc(sizeof(double) * MAXN * MAXN);
    int64_t *act = calloc(CG, sizeof(int64_t)), *Ep = calloc(CG, sizeof(int64_t)), *Ec = calloc(CG, sizeof(int64_t)), *tmp;
    DcxModel *m = malloc(sizeof(DcxModel));
    DcxCoder cd;
    double f[MAXN + 4], wn[MAXN], *w, *a, *bv;
    int c, i, j, q, rc = -1;
    size_t t;
    int64_t p, e, eL, x;

    if (!W || !A || !Bv || !As || !L || !act || !Ep || !Ec || !m || n > MAXN - 4) goto done;
    for (c = 0; c < CG; c++) W[(size_t)c * n] = 1.0;          /* start: the previous sample */
    dcx_model_init(m);
    if (enc) dcx_enc_init(&cd, out); else dcx_dec_init(&cd, in, inlen);
    for (t = 0; t < T; t++) {
        const int32_t *row = X + t * C;
        for (c = c0; c < c1; c++) {
            const int k = c - c0;
            for (i = 0; i < K; i++) f[i] = t >= (size_t)i + 1 ? (double)X[(t - 1 - i) * C + c] : 0.0;
            for (j = 0; j < G; j++) {
                q = g->nb[c * G + j];
                if (!q || c - q < c0) { f[K + 2 * j] = 0.0; f[K + 2 * j + 1] = 0.0; continue; }
                f[K + 2 * j] = (double)row[c - q];             /* an earlier channel: its sample of this instant is known */
                f[K + 2 * j + 1] = t >= 1 ? (double)X[(t - 1) * C + c - q] : 0.0;
            }
            f[n - 1] = 256.0; f[n] = f[n + 1] = f[n + 2] = 0.0;
            w = W + (size_t)k * n;
            {                                                  /* four partial sums, always in this order */
                double s0 = 0, s1 = 0, s2 = 0, s3 = 0, s;
                for (i = 0; i + 3 < n; i += 4) { s0 += w[i] * f[i]; s1 += w[i + 1] * f[i + 1]; s2 += w[i + 2] * f[i + 2]; s3 += w[i + 3] * f[i + 3]; }
                for (; i < n; i++) s0 += w[i] * f[i];
                s = (s0 + s1) + (s2 + s3);
                if (!(s < 2147483647.0)) s = 2147483647.0;
                if (!(s > -2147483648.0)) s = -2147483648.0;
                p = (int64_t)llround(s);
            }
            eL = k > 0 ? Ec[k - 1] : 0;
            if (enc) {
                x = row[c];
                e = dcx_code_pixel(&cd, m, x - p, eL, Ep[k], ctx_of(act[k], eL, Ep[k]), 1);
            } else {
                e = dcx_code_pixel(&cd, m, 0, eL, Ep[k], ctx_of(act[k], eL, Ep[k]), 0);
                X[t * C + c] = (int32_t)(p + e);
            }
            Ec[k] = e;
            act[k] += dcx_abs(e) - (act[k] >> 3);
            if (t % (size_t)U == 0) {
                const double tv = (double)row[c];
                a = A + (size_t)k * np * np; bv = Bv + (size_t)k * n;
                for (i = 0; i < n; i++) {                      /* row i up to the next multiple of four past column i: the entries */
                    const double fi = f[i];                    /* beyond the diagonal are never read, the fixed step lets the compiler use vectors */
                    double *ai = a + (size_t)i * np;
                    const int je = (i + 4) & ~3;
                    for (j = 0; j < je; j += 4) { ai[j] += fi * f[j]; ai[j + 1] += fi * f[j + 1]; ai[j + 2] += fi * f[j + 2]; ai[j + 3] += fi * f[j + 3]; }
                    bv[i] += fi * tv;
                }
            }
        }
        tmp = Ep; Ep = Ec; Ec = tmp;
        if ((t + 1) % (size_t)B == 0) {
            for (c = 0; c < CG; c++) {
                a = A + (size_t)c * np * np; bv = Bv + (size_t)c * n;
                for (i = 0; i < n; i++) for (j = 0; j <= i; j++) As[i * n + j] = a[i * np + j];
                if (solve(As, bv, n, wn, L) == 0) memcpy(W + (size_t)c * n, wn, n * sizeof(double));
                for (i = 0; i < np * np; i++) a[i] *= 0.5;     /* keep half of the history */
                for (i = 0; i < n; i++) bv[i] *= 0.5;
            }
        }
    }
    if (enc) dcx_enc_flush(&cd);
    rc = enc && out->err ? -1 : 0;
done:
    free(W); free(A); free(Bv); free(As); free(L); free(act); free(Ep); free(Ec); free(m);
    return rc;
}

/* the neighbour graph of one group: for every channel the G earlier channels of the group (at most WIN back) whose
   first differences correlate best with its own, on the first samples. Encoder only; the result is transmitted. */
static void graph(const Cfg *g, int c0, int c1, const int32_t *X, uint8_t *nb)
{
    const int C = g->C, G = g->G, CG = c1 - c0;
    const size_t n = g->T > 8001 ? 8000 : (g->T ? g->T - 1 : 0);
    float *d = malloc(sizeof(float) * (n + 1) * (size_t)CG); double *nrm = malloc(sizeof(double) * CG), cor[WIN + 1];
    memset(nb + (size_t)c0 * G, 0, (size_t)CG * G);
    if (!d || !nrm || !n || !G) { free(d); free(nrm); return; }
    for (int c = 0; c < CG; c++) {                             /* first differences of every channel of the group, mean removed */
        float *dc = d + (size_t)c * n; double s = 0, q = 0;
        for (size_t t = 0; t < n; t++) { dc[t] = (float)(X[(t + 1) * C + c0 + c] - X[t * C + c0 + c]); s += dc[t]; }
        s /= (double)n;
        for (size_t t = 0; t < n; t++) { dc[t] -= (float)s; q += (double)dc[t] * dc[t]; }
        nrm[c] = q;
    }
    for (int c = 1; c < CG; c++) {
        const float *dc = d + (size_t)c * n; int lo = c - WIN < 0 ? 0 : c - WIN, m = c - lo;
        for (int q = 0; q < m; q++) {
            const float *dq = d + (size_t)(lo + q) * n; float x0 = 0, x1 = 0, x2 = 0, x3 = 0; size_t t = 0;
            for (; t + 3 < n; t += 4) { x0 += dq[t] * dc[t]; x1 += dq[t + 1] * dc[t + 1]; x2 += dq[t + 2] * dc[t + 2]; x3 += dq[t + 3] * dc[t + 3]; }
            for (; t < n; t++) x0 += dq[t] * dc[t];
            cor[q] = fabs((double)x0 + x1 + x2 + x3) / (sqrt(nrm[lo + q] * nrm[c]) + 1e-30);
        }
        for (int j = 0; j < G && j < m; j++) {
            int best = -1;
            for (int q = 0; q < m; q++) if (cor[q] >= 0 && (best < 0 || cor[q] > cor[best])) best = q;
            if (best < 0) break;
            nb[(size_t)(c0 + c) * G + j] = (uint8_t)(c - (lo + best)); cor[best] = -1;
        }
    }
    free(d); free(nrm);
}

/* ---------------------------------------------------------------- groups on threads */
typedef struct Job { const Cfg *g; int32_t *X; int enc, ngroups, nthreads, id; int *c0, *c1; DcxBuf *out; const uint8_t **in; size_t *inlen; uint8_t *nb; int32_t *og; int32_t **dic; uint32_t *dn; int fail; } Job;

/* Whole numbers behind the samples. A recording program that stretches a 10-bit converter to int16 leaves every
   channel as offset + level * 12 (Open Ephys with a Neuropixels probe: 270 of 384 channels are plain multiples of 12,
   the rest 12 * level + a constant). og[2c] = the channel's first sample, og[2c + 1] = the common divisor of all its
   differences to it; the samples become levels in place. A coder that predicts the samples themselves pays log2(12)
   = 3.6 bits a sample for not knowing this. */
static void levels_fwd(const Cfg *g, int c0, int c1, int32_t *X, int32_t *og, int32_t **dic, uint32_t *dn)
{
    const int C = g->C;
    for (int c = c0; c < c1; c++) {
        dn[c] = 0; dic[c] = NULL;
        if (g->T) {                                   /* ranks when the channel's values are a sparse set */
            int32_t mn = X[c], mx = X[c];
            for (size_t t = 1; t < g->T; t++) { int32_t v = X[t * C + c]; if (v < mn) mn = v; if (v > mx) mx = v; }
            uint64_t R = (uint64_t)((int64_t)mx - mn) + 1;
            uint8_t *seen = R <= (1u << 22) ? calloc(R, 1) : NULL;
            if (seen) {
                uint32_t D = 0;
                for (size_t t = 0; t < g->T; t++) { size_t i = (size_t)(X[t * C + c] - mn); D += !seen[i]; seen[i] = 1; }
                int32_t *map = (uint64_t)D * 5 < R * 4 ? malloc(R * 4) : NULL, *dv = map ? malloc((size_t)D * 4 + 4) : NULL;
                if (map && dv) {
                    uint32_t k = 0;
                    for (uint64_t i = 0; i < R; i++) if (seen[i]) { map[i] = (int32_t)k; dv[k++] = (int32_t)(mn + (int64_t)i); }
                    for (size_t t = 0; t < g->T; t++) X[t * C + c] = map[X[t * C + c] - mn];
                    og[2 * c] = 0; og[2 * c + 1] = 1; dic[c] = dv; dn[c] = D;
                    free(map); free(seen); continue;
                }
                free(map); free(dv); free(seen);
            }
        }
        const int32_t o = g->T ? X[c] : 0; uint32_t d = 0;
        for (size_t t = 0; t < g->T && d != 1; t++) {
            uint32_t a = (uint32_t)llabs((long long)X[t * C + c] - o);
            if (!d) { d = a; continue; }
            if (a % d == 0) continue;
            while (a) { uint32_t r = d % a; d = a; a = r; }
        }
        if (d < 1) d = 1;
        og[2 * c] = o; og[2 * c + 1] = (int32_t)d;
        for (size_t t = 0; t < g->T; t++) X[t * C + c] = (int32_t)(((long long)X[t * C + c] - o) / (long long)d);
    }
}

static int levels_inv(const Cfg *g, int c0, int c1, int32_t *X, const int32_t *og, int32_t *const *dic, const uint32_t *dn)
{
    const int C = g->C;
    for (int c = c0; c < c1; c++) {
        if (dn[c]) {                                  /* a rank outside the list: a damaged stream */
            const int32_t *dv = dic[c]; const uint32_t D = dn[c];
            for (size_t t = 0; t < g->T; t++) { uint32_t r = (uint32_t)X[t * C + c]; if (r >= D) return -1; X[t * C + c] = dv[r]; }
            continue;
        }
        const long long o = og[2 * c], d = og[2 * c + 1];
        for (size_t t = 0; t < g->T; t++) X[t * C + c] = (int32_t)((long long)X[t * C + c] * d + o);
    }
    return 0;
}

static void *worker(void *arg)
{
    Job *j = arg;
    for (int k = j->id; k < j->ngroups; k += j->nthreads) {
        if (j->enc) {
            levels_fwd(j->g, j->c0[k], j->c1[k], j->X, j->og, j->dic, j->dn);
            graph(j->g, j->c0[k], j->c1[k], j->X, j->nb);
            if (run(j->g, j->c0[k], j->c1[k], j->X, &j->out[k], NULL, 0, 1)) j->fail = 1;
        } else if (run(j->g, j->c0[k], j->c1[k], j->X, NULL, j->in[k], j->inlen[k], 0)) j->fail = 1;
        if (levels_inv(j->g, j->c0[k], j->c1[k], j->X, j->og, j->dic, j->dn)) j->fail = 1;   /* the encoder gives the caller its samples back */
    }
    return NULL;
}

static int all_groups(const Cfg *g, int32_t *X, int enc, int ngroups, int nthreads, int *c0, int *c1, DcxBuf *out, const uint8_t **in, size_t *inlen, uint8_t *nb, int32_t *og, int32_t **dic, uint32_t *dn)
{
    pthread_t th[64]; Job jb[64]; int fail = 0;
    if (nthreads > ngroups) nthreads = ngroups;
    if (nthreads > 64) nthreads = 64;
    if (nthreads < 1) nthreads = 1;
    for (int i = 0; i < nthreads; i++) {
        jb[i] = (Job){g, X, enc, ngroups, nthreads, i, c0, c1, out, in, inlen, nb, og, dic, dn, 0};
        if (i && pthread_create(&th[i], NULL, worker, &jb[i])) return -1;
    }
    worker(&jb[0]);
    for (int i = 1; i < nthreads; i++) pthread_join(th[i], NULL);
    for (int i = 0; i < nthreads; i++) fail |= jb[i].fail;
    return fail ? -1 : 0;
}

static double now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec; }
static void put32(uint8_t *p, uint32_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24); }
static void put64(uint8_t *p, uint64_t v) { put32(p, (uint32_t)v); put32(p + 4, (uint32_t)(v >> 32)); }
static uint32_t get32(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }
static uint64_t get64(const uint8_t *p) { return (uint64_t)get32(p) | (uint64_t)get32(p + 4) << 32; }

/* stream: "CHG3" | T u64 | C u32 | K u8 | G u8 | U u8 | bits u8 | B u32 | groups u32 | per group: c0 u32, c1 u32, len u64 |
   graph (C * G bytes) | per channel: offset i32, divisor i32 | dictionary bytes u64 | per channel: varint D (0 = no
   list), and when D > 0 the zigzag varint of the smallest value and D - 1 varints of (gap - 1) | the group streams.
   CHG3 ends with a 32-bit check of the samples (sample_check: 4-lane multiplicative hash over the int32 values); a mismatch is a damaged stream.
   "CHG2" (no dictionary section, no check) still decodes. */
static uint32_t sample_check(const int32_t *X, size_t N)     /* a 4-lane multiplicative 64-bit check of the samples, folded to 32 bits */
{
    uint64_t h[4] = {0x9E3779B97F4A7C15ull, 0xC2B2AE3D27D4EB4Full, 0x165667B19E3779F9ull, 0x27D4EB2F165667C5ull};
    const uint64_t P = 0x100000001B3ull;
    size_t i = 0;
    for (; i + 4 <= N; i += 4) for (int l = 0; l < 4; l++) h[l] = (h[l] ^ (uint32_t)X[i + l]) * P;
    for (; i < N; i++) h[0] = (h[0] ^ (uint32_t)X[i]) * P;
    uint64_t r = h[0] ^ (h[1] * 31) ^ (h[2] * 961) ^ (h[3] * 29791) ^ N; r ^= r >> 29; r *= 0xBF58476D1CE4E5B9ull; r ^= r >> 32;
    return (uint32_t)r;
}
static size_t put_var(uint8_t *p, uint64_t v) { size_t n = 0; while (v >= 128) { p[n++] = (uint8_t)(v | 128); v >>= 7; } p[n++] = (uint8_t)v; return n; }
static int get_var(const uint8_t *p, size_t n, size_t *i, uint64_t *v)
{
    *v = 0;
    for (int sh = 0; sh < 64; sh += 7) { if (*i >= n) return -1; uint8_t b = p[(*i)++]; *v |= (uint64_t)(b & 127) << sh; if (!(b & 128)) return 0; }
    return -1;
}
static uint8_t *encode(const int32_t *X, size_t T, int C, int bits, int K, int G, int B, int groups, int threads, int U, size_t *outlen)
{
    Cfg g = {T, C, K, G, B, U, NULL};
    if (groups > C) groups = C;
    if (groups < 1) groups = 1;
    int *c0 = malloc(sizeof(int) * groups), *c1 = malloc(sizeof(int) * groups);
    DcxBuf *out = calloc(groups, sizeof(DcxBuf)); uint8_t *nb = calloc((size_t)C * (G ? G : 1), 1), *s = NULL, *db = NULL; int32_t *og = calloc((size_t)C * 2, 4);
    int32_t **dic = calloc((size_t)C, sizeof(int32_t *)); uint32_t *dn = calloc((size_t)C, 4); size_t dlen = 0;
    if (!c0 || !c1 || !out || !nb || !og || !dic || !dn) return NULL;
    for (int k = 0; k < groups; k++) { c0[k] = (int)((long long)C * k / groups); c1[k] = (int)((long long)C * (k + 1) / groups); }
    g.nb = nb;
    if (all_groups(&g, (int32_t *)X, 1, groups, threads, c0, c1, out, NULL, NULL, nb, og, dic, dn) == 0) {
        size_t cap = 0;
        for (int c = 0; c < C; c++) cap += 10 + (size_t)dn[c] * 10;
        db = malloc(cap + 1);
        for (int c = 0; db && c < C; c++) {
            dlen += put_var(db + dlen, dn[c]);
            if (dn[c]) {
                int64_t v0 = dic[c][0]; dlen += put_var(db + dlen, (uint64_t)((v0 << 1) ^ (v0 >> 63)));
                for (uint32_t k = 1; k < dn[c]; k++) dlen += put_var(db + dlen, (uint64_t)((int64_t)dic[c][k] - dic[c][k - 1] - 1));
            }
        }
        size_t head = 4 + 8 + 4 + 4 + 4 + 4 + (size_t)groups * 16 + (size_t)C * G + (size_t)C * 8 + 8 + dlen, n = head + 4;
        for (int k = 0; k < groups; k++) n += out[k].n;
        s = db ? malloc(n) : NULL;
        if (s) {
            uint8_t *p = s; memcpy(p, "CHG3", 4); put64(p + 4, T); put32(p + 12, (uint32_t)C); p[16] = (uint8_t)K; p[17] = (uint8_t)G; p[18] = (uint8_t)U; p[19] = (uint8_t)bits;
            put32(p + 20, (uint32_t)B); put32(p + 24, (uint32_t)groups); p += 28;
            for (int k = 0; k < groups; k++, p += 16) { put32(p, (uint32_t)c0[k]); put32(p + 4, (uint32_t)c1[k]); put64(p + 8, out[k].n); }
            memcpy(p, nb, (size_t)C * G); p += (size_t)C * G;
            for (int c = 0; c < C; c++, p += 8) { put32(p, (uint32_t)og[2 * c]); put32(p + 4, (uint32_t)og[2 * c + 1]); }
            put64(p, dlen); p += 8; memcpy(p, db, dlen); p += dlen;
            for (int k = 0; k < groups; k++) { memcpy(p, out[k].d, out[k].n); p += out[k].n; }
            put32(p, sample_check(X, T * (size_t)C));
            *outlen = n;
        }
    }
    for (int k = 0; k < groups; k++) free(out[k].d);
    for (int c = 0; c < C; c++) free(dic[c]);
    free(c0); free(c1); free(out); free(nb); free(og); free(dic); free(dn); free(db);
    return s;
}

/* -> X (T * C int32, malloc), or NULL on a damaged stream */
static int32_t *decode(const uint8_t *s, size_t n, int threads, size_t *T, int *C, int *bits)
{
    if (n < 28 || (memcmp(s, "CHG2", 4) && memcmp(s, "CHG3", 4))) return NULL;
    const int v3 = !memcmp(s, "CHG3", 4);
    if (v3) { if (n < 32) return NULL; n -= 4; }                  /* the sample check at the end */
    Cfg g; g.T = get64(s + 4); g.C = (int)get32(s + 12); g.K = s[16]; g.G = s[17]; g.U = s[18]; *bits = s[19]; g.B = (int)get32(s + 20);
    int groups = (int)get32(s + 24);
    if (g.C < 1 || g.C > 1 << 20 || groups < 1 || groups > g.C || g.B < 1 || g.U < 1 || g.K + 2 * g.G + 1 > MAXN - 4 || g.T > (size_t)1 << 40) return NULL;
    size_t head = 28 + (size_t)groups * 16 + (size_t)g.C * g.G + (size_t)g.C * 8, dpos = head, dlen = 0;
    if (n < head + (v3 ? 8 : 0)) return NULL;
    if (v3) { dlen = get64(s + head); dpos = head + 8; if (dlen > n - dpos) return NULL; head = dpos + dlen; }
    int *c0 = malloc(sizeof(int) * groups), *c1 = malloc(sizeof(int) * groups);
    const uint8_t **in = malloc(sizeof(*in) * groups); size_t *inlen = malloc(sizeof(size_t) * groups), off = head;
    int32_t *X = calloc(g.T * (size_t)g.C + 1, 4); int ok = c0 && c1 && in && inlen && X;
    for (int k = 0; ok && k < groups; k++) {
        const uint8_t *p = s + 28 + (size_t)k * 16;
        c0[k] = (int)get32(p); c1[k] = (int)get32(p + 4); inlen[k] = get64(p + 8); in[k] = s + off;
        if (c0[k] < 0 || c1[k] > g.C || c0[k] >= c1[k] || (k && c0[k] != c1[k - 1]) || inlen[k] > n - off) ok = 0;
        off += inlen[k];
    }
    if (ok && (c0[0] != 0 || c1[groups - 1] != g.C || off != n)) ok = 0;
    g.nb = s + 28 + (size_t)groups * 16;
    int32_t *og = malloc((size_t)g.C * 8 + 8), **dic = calloc((size_t)g.C, sizeof(int32_t *)); uint32_t *dn = calloc((size_t)g.C, 4);
    if (!og || !dic || !dn) ok = 0;
    for (size_t i = 0, c = 0; ok && v3 && c < (size_t)g.C; c++) {      /* the per-channel lists of distinct values */
        uint64_t D, z, gap;
        if (get_var(s + dpos, dlen, &i, &D) || D > g.T) { ok = 0; break; }
        dn[c] = (uint32_t)D;
        if (!D) continue;
        if (get_var(s + dpos, dlen, &i, &z) || !(dic[c] = malloc(D * 4))) { ok = 0; break; }
        int64_t v = (int64_t)(z >> 1) ^ -(int64_t)(z & 1); dic[c][0] = (int32_t)v;
        for (uint64_t k = 1; ok && k < D; k++) { if (get_var(s + dpos, dlen, &i, &gap) || gap > (1ull << 32)) { ok = 0; break; } v += (int64_t)gap + 1; if (v > INT32_MAX) { ok = 0; break; } dic[c][k] = (int32_t)v; }
        if (ok && c + 1 == (size_t)g.C && i != dlen) ok = 0;
    }
    for (int c = 0; ok && c < g.C; c++) { const uint8_t *p = g.nb + (size_t)g.C * g.G + (size_t)c * 8; og[2 * c] = (int32_t)get32(p); og[2 * c + 1] = (int32_t)get32(p + 4); if (og[2 * c + 1] < 1) ok = 0; }
    if (ok && all_groups(&g, X, 0, groups, threads, c0, c1, NULL, in, inlen, NULL, og, dic, dn)) ok = 0;
    if (dic) for (int c = 0; c < g.C; c++) free(dic[c]);
    free(c0); free(c1); free(in); free(inlen); free(og); free(dic); free(dn);
    if (ok && v3 && sample_check(X, g.T * (size_t)g.C) != get32(s + n)) ok = 0;
    if (!ok) { free(X); return NULL; }
    *T = g.T; *C = g.C;
    return X;
}

static int32_t *load(const char *path, int C, int bits, size_t *T)
{
    FILE *f = fopen(path, "rb"); if (!f) return NULL;
    fseek(f, 0, SEEK_END); long long sz = ftello(f); fseek(f, 0, SEEK_SET);
    size_t N = (size_t)(sz / (bits / 8)); *T = N / (size_t)C; N = *T * (size_t)C;
    int32_t *X = malloc(N * 4 + 4);
    if (!X) { fclose(f); return NULL; }
    if (bits == 32) { if (fread(X, 4, N, f) != N) { free(X); X = NULL; } }
    else {
        int16_t *b = malloc(N * 2 + 2);
        if (!b || fread(b, 2, N, f) != N) { free(X); X = NULL; } else for (size_t i = 0; i < N; i++) X[i] = b[i];
        free(b);
    }
    fclose(f); return X;
}

static int save(const char *path, const int32_t *X, size_t N, int bits)
{
    FILE *f = fopen(path, "wb"); if (!f) return -1;
    int rc = 0;
    if (bits == 32) rc = fwrite(X, 4, N, f) != N;
    else { int16_t *b = malloc(N * 2 + 2); if (!b) rc = 1; else { for (size_t i = 0; i < N; i++) b[i] = (int16_t)X[i]; rc = fwrite(b, 2, N, f) != N; free(b); } }
    fclose(f); return rc ? -1 : 0;
}

int main(int argc, char **argv)
{
    if (argc >= 4 && !strcmp(argv[1], "dec")) {
        FILE *f = fopen(argv[2], "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", argv[2]); return 1; }
        fseek(f, 0, SEEK_END); size_t n = (size_t)ftello(f); fseek(f, 0, SEEK_SET);
        uint8_t *s = malloc(n + 1); if (!s || fread(s, 1, n, f) != n) return 1; fclose(f);
        size_t T; int C, bits; double t0 = now();
        int32_t *X = decode(s, n, argc > 4 ? atoi(argv[4]) : 1, &T, &C, &bits);
        if (!X) { fprintf(stderr, "damaged stream\n"); return 1; }
        double t1 = now();
        if (save(argv[3], X, T * (size_t)C, bits)) return 1;
        printf("decoded %zu samples x %d channels in %.3f s\n", T, C, t1 - t0);
        return 0;
    }
    int isenc = argc >= 6 && !strcmp(argv[1], "enc"), o = isenc ? 6 : 5;
    if (!(isenc || (argc >= 5 && !strcmp(argv[1], "bench")))) {
        fprintf(stderr, "usage: chg bench in.raw C 16|32 [K G B groups threads U] | chg enc in.raw C 16|32 out.chg [K G B groups threads U] | chg dec in.chg out.raw [threads]\n"); return 2;
    }
    int C = atoi(argv[3]), bits = atoi(argv[4]);
    int K = argc > o ? atoi(argv[o]) : 8, G = argc > o + 1 ? atoi(argv[o + 1]) : 4, B = argc > o + 2 ? atoi(argv[o + 2]) : 1024;
    int groups = argc > o + 3 ? atoi(argv[o + 3]) : 4, threads = argc > o + 4 ? atoi(argv[o + 4]) : 1, U = argc > o + 5 ? atoi(argv[o + 5]) : 1;
    if (C < 1 || (bits != 16 && bits != 32) || K < 0 || G < 0 || K + 2 * G + 1 > MAXN - 4 || B < 1 || U < 1 || U > 255 || K > 255 || G > 255) { fprintf(stderr, "bad parameters\n"); return 2; }
    size_t T, n = 0; int32_t *X = load(argv[2], C, bits, &T);
    if (!X) { fprintf(stderr, "cannot read %s\n", argv[2]); return 1; }
    double t0 = now(); uint8_t *s = encode(X, T, C, bits, K, G, B, groups, threads, U, &n); double t1 = now();
    if (!s) { fprintf(stderr, "encode failed\n"); return 1; }
    if (isenc) { FILE *f = fopen(argv[5], "wb"); if (!f || fwrite(s, 1, n, f) != n) return 1; fclose(f); }
    size_t T2; int C2, b2; int32_t *Y = decode(s, n, threads, &T2, &C2, &b2); double t2 = now();
    if (!Y || T2 != T || C2 != C || memcmp(X, Y, T * (size_t)C * 4)) { printf("MISMATCH\n"); return 3; }
    printf("bytes=%zu bits/sample=%.4f enc_s=%.3f dec_s=%.3f K=%d G=%d B=%d groups=%d threads=%d U=%d T=%zu C=%d BIT-EXACT\n", n, 8.0 * (double)n / ((double)T * C), t1 - t0, t2 - t1, K, G, B, groups, threads, U, T, C);
    return 0;
}
