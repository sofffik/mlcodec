/* fastdelta3 block coder, instantiated twice (FD_W = 16 and 32). Included by fastdelta3.c only. */
#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)
#define FN(name) CAT(name, FD_W)
#if FD_W == 16
#define UT uint16_t
#define SIGNBIT 0x8000u
#define ESHIFT 7
#else
#define UT uint32_t
#define SIGNBIT 0x80000000u
#define ESHIFT 23
#endif
#define EF(u) (((u) >> ESHIFT) & 0xFF)

static inline uint32_t FN(rd)(const uint8_t *p, size_t i) { UT v; memcpy(&v, p + sizeof(UT) * i, sizeof(UT)); return v; }
static inline void FN(wr)(uint8_t *p, size_t i, uint32_t x) { UT v = (UT)x; memcpy(p + sizeof(UT) * i, &v, sizeof(UT)); }
static inline int64_t FN(ordv)(uint32_t u) { return (u & SIGNBIT) ? -(int64_t)(u & (SIGNBIT - 1)) - 1 : (int64_t)u; }
static inline uint32_t FN(unord)(int64_t o) { return o < 0 ? (uint32_t)((uint64_t)(-(o + 1)) | SIGNBIT) : (uint32_t)o; }

static size_t FN(enc_block)(Scratch *S, const uint8_t *T, const uint8_t *R, const uint8_t *X, size_t n, uint8_t *out)
{
    size_t i, o = 0, rawpos = 0; uint64_t acc = 0; int nb = 0, mode = 1, c, s, nsc = X ? 64 : 1; uint8_t *raw = S->tmp; uint16_t f[NS], used = 0; size_t up;
    if (R) {
        memset(S->h0, 0, sizeof(S->h0)); memset(S->h1, 0, sizeof(S->h1)); memset(S->hs, 0, sizeof(uint32_t) * NS * nsc);
        for (i = 0; i < n; i++) {
            uint32_t t = FN(rd)(T, i), r = FN(rd)(R, i); int64_t d = FN(ordv)(t) - FN(ordv)(r); uint64_t z = ((uint64_t)d << 1) ^ (uint64_t)(d >> 63);
            int L = z ? 64 - __builtin_clzll(z) : 0, e = (int)EF(r);
            S->sym[i] = (uint8_t)L; S->cx[i] = (uint8_t)e; (i & 1 ? S->h1 : S->h0)[e][L]++;
            if (L > 1) { acc |= (z & ((1ull << (L - 1)) - 1)) << nb; nb += L - 1; while (nb >= 8) { raw[rawpos++] = (uint8_t)acc; acc >>= 8; nb -= 8; } }
            if (!(i & 15)) S->hs[X ? (X[i] & 63) : 0][EF(t)]++;
        }
        if (nb) raw[rawpos++] = (uint8_t)acc;
        for (c = 0; c < NC; c++) for (s = 0; s < 40; s++) S->h0[c][s] += S->h1[c][s];
        mode = cost(S->h0, NC, 40) + 8.0 * rawpos <= 16.0 * cost(S->hs, nsc, NS) + (double)n * (FD_W - 8) ? 0 : 1;
    }
    if (mode == 1) {
        int k = FD_W - 9; uint32_t mm = (1u << k) - 1;
        memset(S->h0, 0, sizeof(S->h0)); rawpos = 0; acc = 0; nb = 0;
        for (i = 0; i < n; i++) {
            uint32_t t = FN(rd)(T, i); int e = (int)EF(t), cc = X ? (X[i] & 63) : 0; uint64_t v = ((uint64_t)(t & mm) << 1) | (t >> (FD_W - 1));
            S->sym[i] = (uint8_t)e; S->cx[i] = (uint8_t)cc; S->h0[cc][e]++;
            acc |= v << nb; nb += k + 1; while (nb >= 8) { raw[rawpos++] = (uint8_t)acc; acc >>= 8; nb -= 8; }
        }
        if (nb) raw[rawpos++] = (uint8_t)acc;
    }
    out[o++] = (uint8_t)mode; up = o; o += 2;
    for (c = 0; c < NC; c++) {
        uint16_t k = 0; size_t kp;
        if (!normalise(S->h0[c], f)) continue;
        build_enc(S, c, f); used++; out[o++] = (uint8_t)c; kp = o; o += 2;
        for (s = 0; s < NS; s++) if (f[s]) { out[o++] = (uint8_t)s; memcpy(out + o, &f[s], 2); o += 2; k++; }
        memcpy(out + kp, &k, 2);
    }
    memcpy(out + up, &used, 2);
    {
        uint8_t *p = S->tmp + S->tmpcap; uint32_t x[2] = { RL, RL }, len;
        for (i = n; i-- > 0;) put(&x[i & 1], &p, &S->enc[S->cx[i]][S->sym[i]]);
        p -= 4; memcpy(p, &x[1], 4); p -= 4; memcpy(p, &x[0], 4);
        len = (uint32_t)(S->tmp + S->tmpcap - p);
        memcpy(out + o, &len, 4); o += 4; memcpy(out + o, p, len); o += len;
    }
    memcpy(out + o, raw, rawpos); o += rawpos; memset(out + o, 0, 8);
    return o;
}

static void FN(dec_block)(Scratch *S, const uint8_t *in, const uint8_t *R, const uint8_t *X, uint8_t *T, size_t n)
{
    size_t i, o = 0, bp = 0; int mode = in[o++], c, s, j, u; uint16_t used; uint32_t len, x[2]; const uint8_t *p, *raw;
    memcpy(&used, in + o, 2); o += 2;
    for (u = 0; u < used; u++) {
        uint16_t k; Dec *d; int cum = 0, q; c = in[o++]; memcpy(&k, in + o, 2); o += 2; d = &S->dec[c]; memset(d->f, 0, sizeof(d->f));
        for (j = 0; j < k; j++) { s = in[o++]; memcpy(&d->f[s], in + o, 2); o += 2; }
        for (s = 0; s < NS; s++) { d->c[s] = (uint16_t)cum; for (q = 0; q < d->f[s]; q++) d->slot[cum + q] = (uint8_t)s; cum += d->f[s]; }
    }
    memcpy(&len, in + o, 4); o += 4; p = in + o; raw = p + len;
    memcpy(&x[0], p, 4); memcpy(&x[1], p + 4, 4); p += 8;
    if (mode == 0) {
        for (i = 0; i < n; i++) {
            uint32_t r = FN(rd)(R, i), m, xx = x[i & 1]; const Dec *t = &S->dec[EF(r)]; int L; uint64_t z; int64_t d;
            m = xx & (TOT - 1); L = t->slot[m]; xx = t->f[L] * (xx >> SCALE) + m - t->c[L];
            while (xx < RL) xx = (xx << 8) | *p++;
            x[i & 1] = xx;
            if (L > 1) { int need = L - 1; uint64_t w; memcpy(&w, raw + (bp >> 3), 8); z = ((w >> (bp & 7)) & ((1ull << need) - 1)) | (1ull << need); bp += (size_t)need; }
            else z = (uint64_t)L;
            d = (int64_t)(z >> 1) ^ -(int64_t)(z & 1);
            FN(wr)(T, i, FN(unord)(FN(ordv)(r) + d));
        }
    } else {
        int k = FD_W - 9; uint64_t km = (1ull << (k + 1)) - 1;
        for (i = 0; i < n; i++) {
            uint32_t m, xx = x[i & 1]; const Dec *t = &S->dec[X ? (X[i] & 63) : 0]; int e; uint64_t w, v;
            m = xx & (TOT - 1); e = t->slot[m]; xx = t->f[e] * (xx >> SCALE) + m - t->c[e];
            while (xx < RL) xx = (xx << 8) | *p++;
            x[i & 1] = xx;
            memcpy(&w, raw + (bp >> 3), 8); v = (w >> (bp & 7)) & km; bp += (size_t)(k + 1);
            FN(wr)(T, i, (uint32_t)((v & 1) << (FD_W - 1)) | ((uint32_t)e << k) | (uint32_t)(v >> 1));
        }
    }
}
#undef UT
#undef SIGNBIT
#undef ESHIFT
#undef EF
#undef FN
#undef CAT
#undef CAT_
#undef FD_W
