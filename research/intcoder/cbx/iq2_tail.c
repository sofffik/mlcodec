
/* ---- probe only: quantize_row_iq2_xxs_impl of ggml-quants.c, with switchable fused products (mask gz for the sites of
 * this routine; fz for the shared ones: 0 sum x^2, 1 sigma2 + x^2, 19-32 make_qp_quants) ---- */
#include <stdlib.h>
static int *XM = 0; static uint16_t *XN = 0; static int8_t XG[256][8];
static int xcmp(const void *a, const void *b) { const int *l = (const int *)a, *r = (const int *)b; return l[0] < r[0] ? -1 : l[0] > r[0] ? 1 : l[1] < r[1] ? -1 : l[1] > r[1] ? 1 : 0; }
EXPORT int iq2xxs_init(void) {
    const int ng = 256, ms = 43692, nwant = 2; int *dist2, *noff, num = 0, notin = 0, counter = 0;
    if (XM) return 0;
    for (int k = 0; k < ng; k++) for (int i = 0; i < 8; i++) { int v = GQ_IQ2XXS_GRID[k][i]; XG[k][i] = (int8_t)(2 * (v == 8 ? 0 : v == 25 ? 1 : 2) + 1); }
    int *map = (int *)malloc(ms * sizeof(int)); for (int i = 0; i < ms; i++) map[i] = -1;
    for (int i = 0; i < ng; i++) { int index = 0; for (int k = 0; k < 8; k++) index |= ((XG[i][k] - 1) / 2) << (2 * k); map[index] = i; }
    dist2 = (int *)malloc(2 * ng * sizeof(int)); noff = (int *)malloc(ms * sizeof(int));
    for (int pass = 0; pass < 2; pass++) {
        uint16_t *nb = pass ? (uint16_t *)malloc((size_t)(num + notin) * sizeof(uint16_t)) : 0;
        for (int i = 0; i < ms; i++) {
            int8_t pos[8]; int n = 0, nhave = 1, d2;
            if (pass ? noff[i] < 0 : map[i] >= 0) { if (!pass) noff[i] = -1; continue; }
            for (int k = 0; k < 8; k++) pos[k] = (int8_t)(2 * ((i >> (2 * k)) & 3) + 1);
            for (int j = 0; j < ng; j++) { int d = 0; for (int k = 0; k < 8; k++) d += (XG[j][k] - pos[k]) * (XG[j][k] - pos[k]); dist2[2 * j] = d; dist2[2 * j + 1] = j; }
            qsort(dist2, ng, 2 * sizeof(int), xcmp);
            d2 = dist2[0];
            if (pass) { int lc = noff[i]; uint16_t *start = &nb[lc++]; map[i] = -(noff[i] + 1);
                for (int j = 0; j < ng; j++) { if (dist2[2 * j] > d2) { if (nhave == nwant) break; d2 = dist2[2 * j]; nhave++; } nb[lc++] = (uint16_t)dist2[2 * j + 1]; n++; }
                *start = (uint16_t)n;
            } else {
                for (int j = 0; j < ng; j++) { if (dist2[2 * j] > d2) { if (nhave == nwant) break; d2 = dist2[2 * j]; nhave++; } n++; }
                notin++; num += n; noff[i] = counter; counter += 1 + n;
            }
        }
        if (pass) XN = nb;
    }
    free(dist2); free(noff); XM = map;
    return 0;
}
#define GB(k) ((gz >> (k)) & 1)
#define GA(k, a, b, c) (GB(k) ? __builtin_fmaf((a), (b), (c)) : (a) * (b) + (c))
static int x_ni(uint64_t gz, int k1, int k2, float id, float xv) {   /* nearest_int(0.5f * (id * xv - 1)) */
    float t = GB(k1) ? __builtin_fmaf(id, xv, -1.0f) : id * xv - 1.0f, val = GB(k2) ? __builtin_fmaf(0.5f, t, 12582912.0f) : 0.5f * t + 12582912.0f; int i;
    memcpy(&i, &val, sizeof(int)); return (i & 0x007fffff) - 0x00400000;
}
static int x_best(uint64_t gz, const uint16_t *nb, const float *xval, const float *w, float scale, int8_t *L) {
    int n = nb[0], gi = -1; float best = 3.402823466e38f;
    for (int j = 1; j <= n; j++) {
        const int8_t *pg = XG[nb[j]]; float d2 = 0.0f;
        for (int i = 0; i < 8; i++) { float q = (float)pg[i], diff = GB(3) ? __builtin_fmaf(scale, q, -xval[i]) : scale * q - xval[i]; d2 = GA(4, w[i] * diff, diff, d2); }
        if (d2 < best) { best = d2; gi = nb[j]; }
    }
    for (int i = 0; i < 8; i++) L[i] = (int8_t)((XG[gi][i] - 1) / 2);
    return gi;
}
EXPORT int iq2xxs_requant(const float *ref, int64_t nblk, const float *qwa, uint64_t fz, uint64_t gz, uint8_t *out) {
    const int kMaxQ = 3;
    iq2xxs_init();
    for (int64_t ibl = 0; ibl < nblk; ibl++) {
        const float *xbl = ref + ibl * 256, *qwb = qwa + ibl * 256; uint8_t *y = out + ibl * 66;
        float scales[8], weight[32], xval[32], waux[32], max_scale = 0.0f, sumx2 = 0.0f, sigma2; int8_t L[32], Laux[32]; uint32_t q2[16]; uint8_t bs[4];
        memset(y, 0, 66); memset(q2, 0, sizeof q2);
        for (int i = 0; i < 256; i++) sumx2 = FA(0, xbl[i], xbl[i], sumx2);
        sigma2 = sumx2 / 256.0f;
        for (int ib = 0; ib < 8; ib++) {
            const float *xb = xbl + 32 * ib, *qw = qwb + 32 * ib; float max, scale, eff_max, best = 0.0f; int Li[32];
            for (int i = 0; i < 32; i++) weight[i] = qw[i] * sqrtf(FA(1, xb[i], xb[i], sigma2));
            for (int i = 0; i < 32; i++) waux[i] = sqrtf(weight[i]);
            for (int k = 0; k < 4; k++) {
                int nflip = 0; uint8_t s = 0;
                for (int i = 0; i < 8; i++) { if (xb[8 * k + i] >= 0) xval[8 * k + i] = xb[8 * k + i]; else { xval[8 * k + i] = -xb[8 * k + i]; nflip++; s |= (uint8_t)(1 << i); } }
                if (nflip % 2) {
                    int imin = 0; float min = weight[8 * k] * xb[8 * k] * xb[8 * k];
                    for (int i = 1; i < 8; i++) { float ax = weight[8 * k + i] * xb[8 * k + i] * xb[8 * k + i]; if (ax < min) { min = ax; imin = i; } }
                    xval[8 * k + imin] = -xval[8 * k + imin]; s ^= (uint8_t)(1 << imin);
                }
                bs[k] = s & 127;
            }
            max = xval[0]; for (int i = 1; i < 32; i++) if (xval[i] > max) max = xval[i];
            if (max < 1e-15f) { scales[ib] = 0; continue; }
            scale = z_qp(fz, 32, kMaxQ + 1, xval, Li, weight); eff_max = scale * (float)kMaxQ;
            if (eff_max <= 0) { scales[ib] = 0; continue; }
            for (int i = 0; i < 32; i++) L[i] = (int8_t)Li[i];
            for (int is = -6; is <= 6; is++) {
                float id = GA(0, (float)is, 0.1f, (float)(2 * kMaxQ - 1)) / eff_max, this_scale = 1.0f / id, sumqx = 0.0f, sumq2 = 0.0f;
                for (int k = 0; k < 4; k++) {
                    int u = 0;
                    for (int i = 0; i < 8; i++) { int l = x_ni(gz, 1, 2, id, xval[8 * k + i]); l = l < 0 ? 0 : (l > kMaxQ - 1 ? kMaxQ - 1 : l); Laux[8 * k + i] = (int8_t)l; }
                    for (int i = 0; i < 8; i++) u |= Laux[8 * k + i] << (2 * i);
                    if (XM[u] < 0) x_best(gz, XN - XM[u] - 1, xval + 8 * k, waux + 8 * k, this_scale, Laux + 8 * k);
                }
                for (int i = 0; i < 32; i++) { float w = weight[i], q = (float)(2 * Laux[i] + 1); sumqx = GA(5, w * xval[i], q, sumqx); sumq2 = GA(6, w * q, q, sumq2); }
                if (sumq2 > 0 && sumqx * sumqx > best * sumq2) { scale = sumqx / sumq2; best = scale * sumqx; memcpy(L, Laux, 32); }
            }
            if (scale > 0) {
                float id = 1.0f / scale, sumqx = 0.0f, sumq2 = 0.0f;
                for (int k = 0; k < 4; k++) {
                    int u = 0, gi;
                    for (int i = 0; i < 8; i++) { int l = x_ni(gz, 7, 8, id, xval[8 * k + i]); l = l < 0 ? 0 : (l > kMaxQ - 1 ? kMaxQ - 1 : l); u |= l << (2 * i); }
                    gi = XM[u];
                    if (gi < 0) gi = x_best(gz, XN - XM[u] - 1, xval + 8 * k, waux + 8 * k, scale, L + 8 * k);
                    for (int i = 0; i < 8; i++) L[8 * k + i] = (int8_t)((XG[gi][i] - 1) / 2);
                }
                for (int i = 0; i < 32; i++) { float w = weight[i], q = (float)(2 * L[i] + 1); sumqx = GA(9, w * xval[i], q, sumqx); sumq2 = GA(10, w * q, q, sumq2); }
                if (sumq2 > 0) scale = sumqx / sumq2;
            }
            if (scale < 0) { scale = -scale; for (int k = 0; k < 4; k++) bs[k] = (uint8_t)((~bs[k]) & 127); }
            for (int k = 0; k < 4; k++) {
                int u = 0, gi;
                for (int i = 0; i < 8; i++) u |= L[8 * k + i] << (2 * i);
                gi = XM[u]; if (gi < 0) gi = 0;
                q2[2 * ib] |= (uint32_t)gi << (8 * k); q2[2 * ib + 1] |= (uint32_t)bs[k] << (7 * k);
            }
            scales[ib] = scale; if (scale > max_scale) max_scale = scale;
        }
        if (!(max_scale != 0.0f)) continue;
        {
            float d = max_scale / 31.0f, id = 1.0f / d; uint16_t h = f2h(d);
            y[0] = (uint8_t)h; y[1] = (uint8_t)(h >> 8);
            for (int ib = 0; ib < 8; ib++) { int l = x_ni(gz, 11, 12, id, scales[ib]); l = l < 0 ? 0 : (l > 15 ? 15 : l); q2[2 * ib + 1] |= (uint32_t)l << 28; }
            for (int i = 0; i < 16; i++) { y[2 + 4 * i] = (uint8_t)q2[i]; y[3 + 4 * i] = (uint8_t)(q2[i] >> 8); y[4 + 4 * i] = (uint8_t)(q2[i] >> 16); y[5 + 4 * i] = (uint8_t)(q2[i] >> 24); }
        }
    }
    return 0;
}
