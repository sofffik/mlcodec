/* pwc.c - C11 port of pwc_coder.py (numba prototype), byte-for-byte identical output.
 *
 * Exports:
 *   size_t pwc_enc(const int64_t *frames, int F, int H, int W, uint8_t *buf, size_t cap);
 *   int    pwc_dec(const uint8_t *buf, size_t n, int F, int H, int W, int64_t *out);
 *
 * No dependencies beyond <stdint.h> <stdlib.h> <string.h>.
 *
 * The range coder uses 32-bit range, 64-bit low, LZMA-style carry with cache/csize,
 * 5 flush steps at the end. Models persist across frames (one call = one stream).
 * Integer arithmetic that can overflow in the prototype (numba int64 wraps) is done
 * in uint64_t and reinterpreted, matching two's-complement wrapping exactly.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  define PWC_EXPORT __declspec(dllexport)
#else
#  define PWC_EXPORT __attribute__((visibility("default")))
#endif

#define TOP ((uint64_t)1 << 24)
#define M32 ((uint64_t)0xFFFFFFFFULL)

#define NA 1024              /* cA rows */
#define NB (7 * 6 * 3 * 4 * 16) /* 8064  */
#define NC 60

/* ---- int64 wrapping helpers (match numba int64 two's-complement wrap) ---- */
static int64_t wsub(int64_t a, int64_t b) { return (int64_t)((uint64_t)a - (uint64_t)b); }
static int64_t wadd(int64_t a, int64_t b) { return (int64_t)((uint64_t)a + (uint64_t)b); }
/* numba abs() on int64: abs(INT64_MIN) == INT64_MIN */
static int64_t abs64(int64_t x) { return x < 0 ? (int64_t)(-(uint64_t)x) : x; }

static int qrun(int r)
{
    if (r <= 2) return r;
    if (r <= 4) return 3;
    if (r <= 8) return 4;
    if (r <= 16) return 5;
    return 6;
}

/* ---- output sink for encoder (capacity-checked; prototype writes unchecked) ---- */
typedef struct {
    uint8_t *buf;
    size_t cap;
    size_t pos;
    int overflow;
} Out;

static void out_byte(Out *o, uint8_t b)
{
    if (o->pos < o->cap) o->buf[o->pos] = b;
    else o->overflow = 1;
    o->pos++;
}

/* emit pending byte(s); shared body of renorm + flush in prototype */
static void emit_pending(Out *o, uint64_t lowv, int64_t *cache, int64_t *csize)
{
    int64_t carry = (int64_t)(lowv >> 32);
    int64_t t2 = *cache;
    for (;;) {
        out_byte(o, (uint8_t)((t2 + carry) & 0xFF));
        t2 = 0xFF;
        *csize -= 1;
        if (*csize == 0) break;
    }
    *cache = (int64_t)((lowv >> 24) & 0xFFULL);
}

/* renormalization, encoder. while rng < TOP. */
static void renorm_enc(Out *o, uint64_t *low, uint64_t *rng, int64_t *cache, int64_t *csize)
{
    while (*rng < TOP) {
        uint64_t lowv = *low;
        if ((lowv & M32) < 0xFF000000ULL || (lowv >> 32) != 0)
            emit_pending(o, lowv, cache, csize);
        *csize += 1;
        *low = (lowv & 0x00FFFFFFULL) << 8;
        *rng = (*rng << 8) & M32;
    }
}

/* renormalization, decoder. bytes past end read as 0; never reads outside in. */
static void renorm_dec(const uint8_t *in, size_t inn, size_t *pos, uint64_t *code, uint64_t *rng)
{
    while (*rng < TOP) {
        uint8_t b = (*pos < inn) ? in[*pos] : (uint8_t)0;
        *code = ((*code << 8) | (uint64_t)b) & M32;
        *pos += 1;
        *rng = (*rng << 8) & M32;
    }
}

/* 5 flush steps at end (no rng advance). */
static void flush_enc(Out *o, uint64_t *low, int64_t *cache, int64_t *csize)
{
    int i;
    for (i = 0; i < 5; i++) {
        uint64_t lowv = *low;
        if ((lowv & M32) < 0xFF000000ULL || (lowv >> 32) != 0)
            emit_pending(o, lowv, cache, csize);
        *csize += 1;
        *low = (lowv & 0x00FFFFFFULL) << 8;
    }
}

/* 10 causal mask-neighbour offsets for stream A */
static const int ND[10][2] = {
    {0, -1}, {0, -2}, {0, -3}, {-1, -2}, {-1, -1},
    {-1, 0}, {-1, 1}, {-1, 2}, {-2, -1}, {-2, 0}
};

static int pwc_run(int enc,
                   int64_t *frames, int F, int H, int W,
                   const uint8_t *in, size_t inn, Out *o,
                   int64_t *fill)
{
    /* ---- models ---- */
    size_t nA = NA, nB = NB, nC = NC;
    size_t total = nA * 2 + nA + nB * 3 + nB + nC * 32 + nC;
    int64_t *m = (int64_t *)malloc(total * sizeof(int64_t));
    int64_t *cA, *tA, *cB, *tB, *cC, *tC;
    size_t i;
    int f;

    size_t hw;
    int Feff = F > 0 ? F : 0;
    int Heff = H > 0 ? H : 0;
    int Weff = W > 0 ? W : 0;

    /* range coder state */
    uint64_t low = 0, rng = 0xFFFFFFFFULL, code = 0;
    int64_t cache = 0, csize = 1;
    size_t pos_in = 0;

    /* symbol / context state (mirrors prototype) */
    int64_t sym = 0, vbit = 0, bsym = 0, kraw = 0;
    int64_t wref = 0, nref = 0, s3 = 0, ne = 0, cb = 0, cc = 0, tot2 = 0;
    int64_t *cnt, tot = 1;

    if (!m) return -1;
    cA = m; tA = cA + nA * 2; cB = tA + nA; tB = cB + nB * 3; cC = tB + nB; tC = cC + nC * 32;

    for (i = 0; i < nA * 2; i++) cA[i] = 16;
    for (i = 0; i < nA; i++) tA[i] = 32;
    for (i = 0; i < nB * 3; i++) cB[i] = 16;
    for (i = 0; i < nB; i++) tB[i] = 48;
    for (i = 0; i < nC * 32; i++) cC[i] = 16;
    for (i = 0; i < nC; i++) tC[i] = 512;

    hw = (size_t)Heff * (size_t)Weff;

    if (!enc) {
        int k;
        for (k = 0; k < 5; k++) {
            uint8_t b = (pos_in < inn) ? in[pos_in] : (uint8_t)0;
            code = ((code << 8) | (uint64_t)b) & M32;
            pos_in += 1;
        }
    }

    cnt = cA; /* overwritten before use; matches prototype init cnt=cA[0] */

    for (f = 0; f < Feff; f++) {
        int64_t *img = frames + (size_t)f * hw;
        int y;
        if (hw > 0) memset(fill, 0, hw * sizeof(int64_t));
        for (y = 0; y < Heff; y++) {
            int run = 0, lastsign = 0;
            int64_t last = 0;
            int x;
            for (x = 0; x < Weff; x++) {
                size_t idx = (size_t)y * (size_t)Weff + (size_t)x;
                int ctx = 0, k;
                int stream;

                /* ---------------- A: mask bit ---------------- */
                for (k = 0; k < 10; k++) {
                    int yy = y + ND[k][0];
                    int xx = x + ND[k][1];
                    int b = 0;
                    if (yy >= 0 && xx >= 0 && xx < Weff)
                        b = img[(size_t)yy * (size_t)Weff + (size_t)xx] > 0 ? 1 : 0;
                    ctx |= b << k;
                }

                for (stream = 0; stream < 3; stream++) {
                    int nsym;

                    /* choose model row + symbol */
                    if (stream == 0) {
                        cnt = &cA[(size_t)ctx * 2];
                        tot = tA[ctx];
                        nsym = 2;
                        if (enc) sym = img[idx] > 0 ? 1 : 0;
                    } else if (stream == 1) {
                        int stepabove = 3, holes, eq;
                        int64_t nw, nn;
                        if (enc && img[idx] == 0) break;
                        if (!enc && vbit == 0) break;

                        wref = x > 0 ? fill[(size_t)y * Weff + x - 1]
                                     : (y > 0 ? fill[(size_t)(y - 1) * Weff + x] : 1);
                        nref = y > 0 ? fill[(size_t)(y - 1) * Weff + x] : wref;

                        if (y > 0) {
                            int sl = (x > 0 && fill[(size_t)(y - 1) * Weff + x] != fill[(size_t)(y - 1) * Weff + x - 1]);
                            int sr = (x + 1 < Weff && fill[(size_t)(y - 1) * Weff + x + 1] != fill[(size_t)(y - 1) * Weff + x]);
                            stepabove = (sl && sr) ? 2 : (sl ? 0 : (sr ? 1 : 3));
                        }

                        holes = (x > 0 && img[idx - 1] == 0 ? 1 : 0)
                              + 2 * (y > 0 && img[(size_t)(y - 1) * Weff + x] == 0 ? 1 : 0);

                        s3 = lastsign == 0 ? 0 : (lastsign > 0 ? 1 : 2);

                        cb = ((qrun(run) * 6 + (holes == 0 ? stepabove : 4 + (holes >> 1))) * 3 + s3) * 4 + holes;

                        nw = (y > 0 && x > 0) ? fill[(size_t)(y - 1) * Weff + x - 1] : nref;
                        ne = (y > 0 && x + 1 < Weff) ? fill[(size_t)(y - 1) * Weff + x + 1] : nref;
                        nn = (y > 1) ? fill[(size_t)(y - 2) * Weff + x] : nref;
                        eq = (nref == nw ? 1 : 0) + 2 * (nref == ne ? 1 : 0)
                           + 4 * (wref == nw ? 1 : 0) + 8 * (nn == nref ? 1 : 0);
                        cb = (cb * 16 + eq) % NB;

                        cnt = &cB[(size_t)cb * 3];
                        tot = tB[cb];
                        nsym = 3;

                        if (enc) {
                            int64_t cur = img[idx];
                            sym = cur == wref ? 0 : (cur == nref ? 1 : 2);
                        }
                    } else {
                        int64_t dn, dd;
                        if (bsym != 2) break;

                        dn = abs64(wsub(nref, wref));
                        cc = s3 * 4 + (dn == 0 ? 0 : (dn == 1 ? 1 : (dn <= 3 ? 2 : 3)));
                        dd = wsub(ne, nref);
                        cc = cc * 5 + (dd == 0 ? 0 : (dd == 1 ? 1 : (dd == -1 ? 2 : (dd > 1 ? 3 : 4))));

                        cnt = &cC[(size_t)cc * 32];
                        tot = tC[cc];
                        nsym = 32;

                        if (enc) {
                            int64_t kk = wsub(img[idx], wref);
                            sym = (kk >= -15 && kk <= 15) ? (int)kk + 15 : 31;
                        }
                    }

                    /* ---------------- range code one symbol from (cnt, tot) ---------------- */
                    {
                        uint64_t r = rng / (uint64_t)tot;
                        if (enc) {
                            int64_t cum = 0;
                            int s;
                            for (s = 0; s < sym; s++) cum += cnt[s];
                            low += r * (uint64_t)cum;
                            rng = r * (uint64_t)cnt[sym];
                            renorm_enc(o, &low, &rng, &cache, &csize);
                        } else {
                            uint64_t v = code / r;
                            int64_t cum = 0;
                            int s = 0;
                            if (v >= (uint64_t)tot) v = (uint64_t)(tot - 1);
                            while (s + 1 < nsym && cum + cnt[s] <= (int64_t)v) {
                                cum += cnt[s];
                                s += 1;
                            }
                            sym = s;
                            code -= r * (uint64_t)cum;
                            rng = r * (uint64_t)cnt[sym];
                            renorm_dec(in, inn, &pos_in, &code, &rng);
                        }
                    }

                    /* ---------------- model update ---------------- */
                    {
                        int64_t *totptr;
                        cnt[sym] += 32;
                        if (stream == 0) { tA[ctx] += 32; totptr = &tA[ctx]; }
                        else if (stream == 1) { tB[cb] += 32; totptr = &tB[cb]; }
                        else { tC[cc] += 32; totptr = &tC[cc]; }
                        tot2 = *totptr;
                        if (tot2 > 65536) {
                            int64_t t3 = 0;
                            int s;
                            for (s = 0; s < nsym; s++) {
                                cnt[s] = (cnt[s] + 1) >> 1;
                                t3 += cnt[s];
                            }
                            *totptr = t3;
                        }
                    }

                    if (stream == 0) {
                        vbit = sym;
                    } else if (stream == 1) {
                        bsym = sym;
                        if (!enc) {
                            if (sym == 0) img[idx] = wref;
                            else if (sym == 1) img[idx] = nref;
                        }
                    } else {
                        if (sym == 31) {
                            /* escape: raw 16-bit (value - wref + 32768) as two uniform bytes */
                            int byte;
                            kraw = 0;
                            for (byte = 0; byte < 2; byte++) {
                                uint64_t r2 = rng / 256;
                                if (enc) {
                                    int64_t xv = wadd(wsub(img[idx], wref), 32768);
                                    int shift = 8 * (1 - byte);
                                    int bv = (int)(((uint64_t)xv >> shift) & 0xFFULL);
                                    low += r2 * (uint64_t)bv;
                                    rng = r2;
                                    renorm_enc(o, &low, &rng, &cache, &csize);
                                } else {
                                    int64_t bv = (int64_t)(code / r2);
                                    if (bv > 255) bv = 255;
                                    code -= r2 * (uint64_t)bv;
                                    rng = r2;
                                    if (byte == 0) kraw = bv << 8;
                                    else kraw |= bv;
                                    renorm_dec(in, inn, &pos_in, &code, &rng);
                                }
                            }
                            if (!enc) img[idx] = wadd(wadd(wref, kraw), -32768);
                        } else if (!enc) {
                            img[idx] = wadd(wadd(wref, sym), -15);
                        }
                    }

                    if (stream == 0 && sym == 0) {
                        if (!enc) img[idx] = 0;
                        break;
                    }
                }

                /* ---------------- causal state after the pixel ---------------- */
                if (img[idx] > 0) {
                    if (x > 0 || y > 0) {
                        int64_t wr = x > 0 ? fill[(size_t)y * Weff + x - 1]
                                           : (y > 0 ? fill[(size_t)(y - 1) * Weff + x] : 1);
                        if (img[idx] != wr) {
                            lastsign = img[idx] > wr ? 1 : -1;
                            run = 0;
                        } else {
                            run += 1;
                        }
                    }
                    last = img[idx];
                }
                fill[idx] = last > 0 ? last : (y > 0 ? fill[(size_t)(y - 1) * Weff + x] : 1);
            }
        }
    }

    if (enc) flush_enc(o, &low, &cache, &csize);

    free(m);
    return 0;
}

PWC_EXPORT size_t pwc_enc(const int64_t *frames, int F, int H, int W, uint8_t *buf, size_t cap)
{
    size_t hw = (size_t)(H > 0 ? H : 0) * (size_t)(W > 0 ? W : 0);
    int64_t *fill = NULL;
    Out o;
    int rc;

    if (hw > 0) {
        fill = (int64_t *)malloc(hw * sizeof(int64_t));
        if (!fill) return 0;
    }

    o.buf = buf; o.cap = cap; o.pos = 0; o.overflow = 0;

    rc = pwc_run(1, (int64_t *)frames, F, H, W, NULL, 0, &o, fill);

    free(fill);

    if (rc != 0) return 0;
    if (o.overflow) return 0;
    return o.pos;
}

PWC_EXPORT int pwc_dec(const uint8_t *buf, size_t n, int F, int H, int W, int64_t *out)
{
    size_t hw = (size_t)(H > 0 ? H : 0) * (size_t)(W > 0 ? W : 0);
    size_t total = (size_t)(F > 0 ? F : 0) * hw;
    int64_t *fill = NULL;
    int rc;

    if (total > 0) memset(out, 0, total * sizeof(int64_t));

    if (hw > 0) {
        fill = (int64_t *)malloc(hw * sizeof(int64_t));
        if (!fill) return -1;
    }

    rc = pwc_run(0, out, F, H, W, buf, n, NULL, fill);

    free(fill);
    return rc == 0 ? 0 : -1;
}
