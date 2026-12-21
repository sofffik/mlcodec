/* mlreplay: reproducible replay of one optimizer step, bit-identical on any IEEE-754 CPU (x86-64 with FMA, ARM64).
 *
 * Used by mlcodec.replay: a per-step checkpoint stores the gradient and, for every state tensor, the correction between
 * this replay and the state the GPU really produced. Restoring = this replay + the correction, bit for bit.
 *
 * Rules that make the result the same on every machine:
 *   - fixed operation order, no contraction by the compiler (built with -ffp-contract=off, never -ffast-math);
 *   - fused multiply-adds only where the reference GPU kernel has them, written as __builtin_fma / __builtin_fmaf
 *     (correctly rounded by definition); sqrt and division are IEEE-exact operations;
 *   - every per-step scalar (bias corrections, step size) is computed once by the writer and passed in, so the reader
 *     never calls pow() or another library function whose last bit may differ between systems.
 *
 * Recipes, each matched against PyTorch's CUDA kernels on every value of GPU captures (RTX 4050, torch 2.5.1):
 *   adamw_fused    torch.optim.AdamW(fused=True)   moments in double with fma (the kernel's hyper-parameters are doubles)
 *   adamw_foreach  torch.optim.AdamW(foreach=True) float ops in the multi-tensor order, fma where CUDA contracts
 *   sgd_fused      torch.optim.SGD(fused=True)     double arithmetic with fma
 *   sgd_foreach    torch.optim.SGD(foreach=True)   float ops, fma where CUDA contracts (also nesterov=True)
 * Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md). */
#include <stddef.h>
#include <math.h>
/* Every NaN the replay writes is the one canonical quiet NaN (0x7fc00000): which NaN bits an operation produces differs
   between x86 and ARM (and with the compiler's code path), so without this a state holding NaN would not restore bit for
   bit on another CPU. The GPU's own NaN bits are kept by the correction. */
static inline float canon(float x) { return x == x ? x : __builtin_nanf(""); }
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

/* Each Adam output is a fresh array, disjoint from all inputs and other outputs.
   This lets the compiler vectorize the independent updates without changing their order per element. */
/* sc (double): lr*wd, beta1, 1-beta1, beta2, 1-beta2, eps, bias_correction2_sqrt (a float value), step_size (a float value) */
API void mlr_adamw_fused(size_t n, const float *w, const float *m, const float *v, const float *g, const double *sc,
                         float *restrict wo, float *restrict mo, float *restrict vo)
{
    const double lw = sc[0], b1 = sc[1], c1 = sc[2], b2 = sc[3], c2 = sc[4], eps = sc[5];
    const float bc2s = (float)sc[6], ss = (float)sc[7];
    size_t i;
    for (i = 0; i < n; i++) {
        double p = (double)w[i], gd = (double)g[i];
        float p1 = (float)(p - lw * p);                                     /* param -= lr * weight_decay * param */
        float m1 = (float)__builtin_fma(b1, (double)m[i], c1 * gd);         /* beta1 * m + (1 - beta1) * g */
        float v1 = (float)__builtin_fma(b2, (double)v[i], (c2 * gd) * gd);  /* beta2 * v + (1 - beta2) * g * g */
        float den = (float)((double)(sqrtf(v1) / bc2s) + eps);              /* sqrt(v) / bc2_sqrt + eps */
        wo[i] = canon(p1 - (ss * m1) / den); mo[i] = canon(m1); vo[i] = canon(v1);   /* param -= step_size * m / denom */
    }
}

/* The fused kernel of newer PyTorch (seen on torch 2.14.1, CUDA 13.0, Tesla T4 and A100): everything in float, the
   hyper-parameters converted to float first.
   sf (float): lr*wd, beta1, 1-beta1, beta2, 1-beta2, eps, bias_correction2_sqrt, step_size = lr / bias_correction1 */
API void mlr_adamw_fused32(size_t n, const float *w, const float *m, const float *v, const float *g, const float *sf,
                           float *restrict wo, float *restrict mo, float *restrict vo)
{
    const float lw = sf[0], b1 = sf[1], c1 = sf[2], b2 = sf[3], c2 = sf[4], eps = sf[5], bc2s = sf[6], ss = sf[7];
    size_t i;
    for (i = 0; i < n; i++) {
        float p1 = __builtin_fmaf(-lw, w[i], w[i]);                         /* param -= lr * weight_decay * param */
        float m1 = __builtin_fmaf(b1, m[i], c1 * g[i]);                     /* beta1 * m + (1 - beta1) * g */
        float v1 = __builtin_fmaf(b2, v[i], c2 * (g[i] * g[i]));            /* beta2 * v + (1 - beta2) * (g * g) */
        float den = sqrtf(v1) / bc2s + eps;
        wo[i] = canon(p1 - (ss * m1) / den); mo[i] = canon(m1); vo[i] = canon(v1);
    }
}

/* sf (float): 1 - lr*wd, 1-beta1, beta2, 1-beta2, bias_correction2_sqrt, -(lr / bias_correction1), eps */
API void mlr_adamw_foreach(size_t n, const float *w, const float *m, const float *v, const float *g, const float *sf,
                           float *restrict wo, float *restrict mo, float *restrict vo)
{
    const float dec = sf[0], c1 = sf[1], b2 = sf[2], c2 = sf[3], bc2s = sf[4], step = sf[5], eps = sf[6];
    size_t i;
    for (i = 0; i < n; i++) {
        float p1 = w[i] * dec;                                              /* _foreach_mul_(params, 1 - lr * wd) */
        float m1 = __builtin_fmaf(c1, g[i] - m[i], m[i]);                   /* _foreach_lerp_(m, g, 1 - beta1), weight < 0.5 */
        float v1 = __builtin_fmaf(c2, g[i] * g[i], v[i] * b2);              /* mul_(beta2), addcmul_(g, g, 1 - beta2) */
        float den = sqrtf(v1) / bc2s + eps;                                 /* sqrt, div_(bc2_sqrt), add_(eps) */
        wo[i] = canon(__builtin_fmaf(step, m1 / den, p1)); mo[i] = canon(m1); vo[i] = canon(v1); /* addcdiv_(params, m, denom, step_size) */
    }
}

/* sc (double): lr, momentum, 1-dampening, weight_decay, nesterov (0/1), first (1: no buffer yet, buffer = gradient).
   b may be NULL when momentum == 0 (then bo is not written). */
API void mlr_sgd_fused(size_t n, const float *w, const float *b, const float *g, const double *sc, float *wo, float *bo)
{
    const double lr = sc[0], mom = sc[1], c = sc[2], wd = sc[3]; const int nest = sc[4] != 0.0, first = sc[5] != 0.0;
    size_t i;
    for (i = 0; i < n; i++) {
        double p = (double)w[i];
        float gw = wd != 0.0 ? (float)__builtin_fma(wd, p, (double)g[i]) : g[i];   /* grad += weight_decay * param */
        float u = gw;
        if (mom != 0.0) {
            float b1 = first ? gw : (float)__builtin_fma(mom, (double)b[i], c * (double)gw);   /* buf = mom * buf + (1 - d) * grad */
            bo[i] = canon(b1); u = nest ? (float)__builtin_fma(mom, (double)b1, (double)gw) : b1;
        }
        wo[i] = canon((float)__builtin_fma(-lr, (double)u, p));                    /* param -= lr * grad */
    }
}

/* sf (float): lr, momentum, 1-dampening, weight_decay, nesterov (0/1), first (1: no buffer yet) */
API void mlr_sgd_foreach(size_t n, const float *w, const float *b, const float *g, const float *sf, float *wo, float *bo)
{
    const float lr = sf[0], mom = sf[1], c = sf[2], wd = sf[3]; const int nest = sf[4] != 0.0f, first = sf[5] != 0.0f;
    size_t i;
    for (i = 0; i < n; i++) {
        float gw = wd != 0.0f ? __builtin_fmaf(wd, w[i], g[i]) : g[i];     /* _foreach_add(grads, params, alpha=wd) */
        float u = gw;
        if (mom != 0.0f) {
            float b1 = first ? gw : __builtin_fmaf(c, gw, b[i] * mom);      /* mul_(momentum), add_(grads, alpha=1-d) */
            bo[i] = canon(b1); u = nest ? __builtin_fmaf(mom, b1, gw) : b1;        /* nesterov: add_(bufs, alpha=momentum) */
        }
        wo[i] = canon(__builtin_fmaf(-lr, u, w[i]));                               /* _foreach_add_(params, grads, alpha=-lr) */
    }
}

API int mlr_version(void) { return 2; }
