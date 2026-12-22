#define HD __device__ __forceinline__
#include "codec.h"
__device__ __forceinline__ u32 bits(float x) { return __float_as_uint(x); }
__device__ __forceinline__ float canon(float x) { return x == x ? x : __uint_as_float(0x7fc00000u); }
/* The two recipes of src_c/replay.c, compiled with contraction off. */
__device__ __forceinline__ void update(int kind, float &w, float &m, float &v, float g, const double *sc) {
    if (kind == 0) {
        double p = w, gd = g; float bc = (float)sc[6], ss = (float)sc[7];
        float p1 = (float)(p - sc[0] * p), m1 = (float)fma(sc[1], (double)m, sc[2] * gd);
        float v1 = (float)fma(sc[3], (double)v, (sc[4] * gd) * gd);
        float den = (float)((double)(sqrtf(v1) / bc) + sc[5]);
        w = canon(p1 - (ss * m1) / den); m = canon(m1); v = canon(v1);
    } else {
        float lw = sc[0], b1 = sc[1], c1 = sc[2], b2 = sc[3], c2 = sc[4], eps = sc[5], bc = sc[6], ss = sc[7];
        float p1 = fmaf(-lw, w, w), m1 = fmaf(b1, m, c1 * g), v1 = fmaf(b2, v, c2 * (g * g));
        float den = sqrtf(v1) / bc + eps;
        w = canon(p1 - (ss * m1) / den); m = canon(m1); v = canon(v1);
    }
}
/* One pass over state and gradient: checksums of the present state and of the predicted next one, sampled histograms. */
extern "C" __global__ void check(const float *w, const float *m, const float *v, const float *g, u64 n, float coef, int scale, int kind,
                                 double s0, double s1, double s2, double s3, double s4, double s5, double s6, double s7, u64 *h, u32 *hist, int every) {
    const double sc[8] = {s0, s1, s2, s3, s4, s5, s6, s7};
    u64 T = (u64)gridDim.x * blockDim.x, t = (u64)blockIdx.x * blockDim.x + threadIdx.x, a[6] = {0};
    for (u64 i = t; i < n; i += T) {
        float x = w[i], y = m[i], z = v[i], q = g[i]; u32 b = bits(q);
        a[0] += mix(bits(x), i); a[1] += mix(bits(y), i); a[2] += mix(bits(z), i);
        update(kind, x, y, z, scale ? q * coef : q, sc);
        a[3] += mix(bits(x), i); a[4] += mix(bits(y), i); a[5] += mix(bits(z), i);
        if (hist && (i >> 5) % every == 0) {
            u32 e = b >> 23 & 255, mm = b & 0x7fffff; atomicAdd(hist + e, 1);
            if (e) atomicAdd(hist + 256 + (mm ? __ffs(mm) - 1 : ZM), 1);
        }
    }
    for (int k = 0; k < 6; k++) atomicAdd(h + k, a[k]);
}
extern "C" __global__ void hash(const float *w, const float *m, const float *v, u64 n, u64 *h) {
    u64 T = (u64)gridDim.x * blockDim.x, t = (u64)blockIdx.x * blockDim.x + threadIdx.x, a[3] = {0};
    for (u64 i = t; i < n; i += T) { a[0] += mix(bits(w[i]), i); a[1] += mix(bits(m[i]), i); a[2] += mix(bits(v[i]), i); }
    for (int k = 0; k < 3; k++) atomicAdd(h + k, a[k]);
}
extern "C" __global__ void measure(const u32 *g, u64 n, const u32 *te, const u32 *tt, int *words) {
    u64 c = (u64)blockIdx.x * blockDim.x + threadIdx.x, i = c * CHUNK, e = i + CHUNK < n ? i + CHUNK : n;
    if (i >= n) return;
    u32 any = 0; int s = 0;
    for (; i < e; i++) { u32 x = g[i]; any |= x; s += value_bits(x, te, tt, __ffs(x & 0x7fffff) - 1); }
    words[c] = any ? (s + 31) / 32 : 0;
}
extern "C" __global__ void encode(const u32 *g, u64 n, const u32 *te, const u32 *tt, const int *words, const long long *ends, long long base, u32 *out) {
    u64 c = (u64)blockIdx.x * blockDim.x + threadIdx.x, i = c * CHUNK, e = i + CHUNK < n ? i + CHUNK : n;
    if (i >= n || !words[c]) return;
    u32 *o = out + base + ends[c] - words[c]; u64 acc = 0; int have = 0;
#define PUT(v, k) { acc |= (u64)(v) << have; have += (k); if (have >= 32) { *o++ = (u32)acc; acc >>= 32; have -= 32; } }
    for (; i < e; i++) {
        u32 x = g[i], ex = x >> 23 & 255, m = x & 0x7fffff;
        PUT(te[ex] & 0xffff, te[ex] >> 16);
        if (!ex) { PUT(x != 0, 1); if (x) PUT(x, 32); }
        else {
            int tz = m ? __ffs(m) - 1 : ZM; u32 k = tt[tz];
            PUT(x >> 31, 1); PUT(k & 0xffff, k >> 16);
            if (m) PUT(m >> (tz + 1), 22 - tz);
        }
    }
    if (have) *o = (u32)acc;
}
/* Decode a gradient and apply the recorded update in place. */
extern "C" __global__ void apply(float *w, float *m, float *v, u64 n, const u32 *de, const u32 *dt, const int *words, const long long *ends, long long base,
                                 const u32 *in, float coef, int scale, int kind, double s0, double s1, double s2, double s3, double s4, double s5, double s6, double s7) {
    const double sc[8] = {s0, s1, s2, s3, s4, s5, s6, s7};
    u64 c = (u64)blockIdx.x * blockDim.x + threadIdx.x, i = c * CHUNK, e = i + CHUNK < n ? i + CHUNK : n;
    if (i >= n) return;
    const u32 *src = in + base + ends[c] - words[c]; long long pos = 0, end = words[c]; u64 acc = 0; int have = 0;
    for (; i < e; i++) {
        u32 x = 0;
        if (end) {
#include "decode.h"
        }
        float g = __uint_as_float(x), a = w[i], b = m[i], d = v[i];
        update(kind, a, b, d, scale ? g * coef : g, sc); w[i] = a; m[i] = b; v[i] = d;
    }
}
