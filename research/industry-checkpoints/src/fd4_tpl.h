/* fastdelta4 block coder, instantiated twice (FD_W = 16 and 32). Included by fastdelta4.c only.
 * Speed changes against fastdelta3: no data-dependent branches in the hot loops (16-bit rANS renormalisation with conditional
 * moves, 64-bit bit writer / reader), 4 interleaved rANS states, decode split in two passes (lengths, then values),
 * byte-aligned raw part in SINGLE mode, small decode tables (11-bit probabilities, at most MAXOWN + 1 tables in DELTA mode)
 * so the active tables stay in the L1 cache, restrict-qualified pointers so the compiler keeps state in registers. */
#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)
#define FN(name) CAT(name, FD_W)
#if FD_W == 16
#define UT uint16_t
#define ST int16_t
#define MAGMASK 0x7FFFu
#define ESHIFT 7
#define RAWB 1
#else
#define UT uint32_t
#define ST int32_t
#define MAGMASK 0x7FFFFFFFu
#define ESHIFT 23
#define RAWB 3
#endif
#define EF(u) (((u) >> ESHIFT) & 0xFF)

static inline uint32_t FN(rd)(const uint8_t *p, size_t i) { UT v; memcpy(&v, p + sizeof(UT) * i, sizeof(UT)); return v; }
static inline void FN(wr)(uint8_t *p, size_t i, uint32_t x) { UT v = (UT)x; memcpy(p + sizeof(UT) * i, &v, sizeof(UT)); }
/* sign-magnitude float bits <-> ordered whole number; the same branch-free operation both ways */
static inline int64_t FN(ordv)(uint32_t u) { uint32_t v = u ^ (((u >> (FD_W - 1)) & 1u) * MAGMASK); return (int64_t)(ST)(UT)v; }
static inline uint32_t FN(unord)(int64_t o) { uint32_t v = (uint32_t)(UT)(ST)o; return (uint32_t)(UT)(v ^ (((v >> (FD_W - 1)) & 1u) * MAGMASK)); }

static size_t FN(enc_block)(Scratch *S, const uint8_t *T, const uint8_t *R, const uint8_t *X, size_t n, uint8_t *out)
{
    size_t i, o = 0, rawlen = 0; int mode = 1, c, s, l, nctx; uint8_t *restrict raw = S->tmp, *restrict sym = S->sym, *restrict cx = S->cx; uint16_t f[NS], used = 0; size_t up;
    uint8_t map[256]; PROF_T0
    if (R) {
        uint64_t acc = 0; unsigned nb = 0; size_t pos = 0; uint64_t cd = 0, cs = 0; int nsc = X ? 64 : 1; uint32_t (*restrict hd)[NC][NSD] = S->hd;
        memset(S->hd, 0, sizeof(S->hd)); memset(S->hs[0], 0, sizeof(S->hs[0]));
#pragma clang loop vectorize(disable) interleave(disable)
        for (i = 0; i < n; i++) {
            uint32_t t = FN(rd)(T, i), r = FN(rd)(R, i); int64_t d = FN(ordv)(t) - FN(ordv)(r); uint64_t z = ((uint64_t)d << 1) ^ (uint64_t)(d >> 63);
            unsigned L = (unsigned)(64 - __builtin_clzll(z | 1)) - (unsigned)(z == 0), e = EF(r), len = L - (L != 0);
            sym[i] = (uint8_t)L; cx[i] = (uint8_t)e; hd[i & 3][e][L]++;
            acc |= (z & (((uint64_t)1 << len) - 1)) << nb; nb += len; memcpy(raw + pos, &acc, 8); pos += nb >> 3; acc >>= (nb & 56); nb &= 7;
        }
        if (nb) { memcpy(raw + pos, &acc, 8); pos++; }
        rawlen = pos;
        for (i = 0; i < n; i += 16) S->hs[0][X ? (X[i] & 63) : 0][EF(FN(rd)(T, i))]++;
        for (c = 0; c < NC; c++) { for (s = 0; s < NSD; s++) S->hd[0][c][s] += S->hd[1][c][s] + S->hd[2][c][s] + S->hd[3][c][s]; cd += cost_row(S->hd[0][c], NSD); }
        for (c = 0; c < nsc; c++) cs += cost_row(S->hs[0][c], NS);
        mode = (cd >> 16) + 8 * (uint64_t)rawlen <= 16 * (cs >> 16) + (uint64_t)n * RAWB * 8 ? 0 : 1;
    }
    if (mode == 0) {
        /* keep at most MAXOWN exponent classes with a table of their own (the most frequent); all others share one table.
           This bounds the decode tables to what fits in the L1 cache whatever the data looks like. */
        uint64_t tot[NC]; int own[MAXOWN], k, j, ncls;
        for (c = 0; c < NC; c++) { tot[c] = 0; for (s = 0; s < NSD; s++) tot[c] += S->hd[0][c][s]; }
        for (k = 0; k < MAXOWN; k++) { int best = -1; for (c = 0; c < NC; c++) if (tot[c] && (best < 0 || tot[c] > tot[best])) best = c; if (best < 0) break; own[k] = best; tot[best] = 0; }
        ncls = k; memset(map, ncls, 256);
        for (j = 0; j < ncls; j++) map[own[j]] = (uint8_t)j;
        memset(S->hm, 0, sizeof(S->hm));
        for (c = 0; c < NC; c++) for (s = 0; s < NSD; s++) S->hm[map[c]][s] += S->hd[0][c][s];
        out[o++] = 0; out[o++] = (uint8_t)ncls; for (j = 0; j < ncls; j++) out[o++] = (uint8_t)own[j];
        nctx = ncls + 1; l = NSD;
    } else {
        int k = FD_W - 9; uint32_t mm = (1u << k) - 1; uint32_t (*restrict hs)[64][NS] = S->hs;
        memset(S->hs, 0, sizeof(S->hs));
        for (i = 0; i < n; i++) {
            uint32_t t = FN(rd)(T, i), e = EF(t), cc = X ? (X[i] & 63u) : 0, v = ((t & mm) << 1) | (t >> (FD_W - 1));
            sym[i] = (uint8_t)e; cx[i] = (uint8_t)cc; hs[i & 3][cc][e]++;
#if FD_W == 16
            raw[i] = (uint8_t)v;
#else
            memcpy(raw + 3 * i, &v, 4);
#endif
        }
        rawlen = n * RAWB;
        for (c = 0; c < 64; c++) for (s = 0; s < NS; s++) S->hs[0][c][s] += S->hs[1][c][s] + S->hs[2][c][s] + S->hs[3][c][s];
        for (c = 0; c < 256; c++) map[c] = (uint8_t)(c & 63);
        out[o++] = 1; nctx = 64; l = NS;
    }
    PROF_ADD(prof_e1)
    up = o; o += 2;
    for (c = 0; c < nctx; c++) {
        uint16_t k = 0; size_t kp;
        if (!normalise(mode ? S->hs[0][c] : S->hm[c], l, f)) continue;
        build_enc(S, c, f, l); used++; out[o++] = (uint8_t)c; kp = o; o += 2;
        for (s = 0; s < l; s++) if (f[s]) { out[o++] = (uint8_t)s; memcpy(out + o, &f[s], 2); o += 2; k++; }
        memcpy(out + kp, &k, 2);
    }
    memcpy(out + up, &used, 2);
    {
        uint16_t *restrict p = S->words + S->wcap; uint32_t len, x[NL]; const Enc (*restrict en)[NS] = (const Enc (*)[NS])S->enc; int q;
#define ENT(ii) (&en[map[cx[ii]]][sym[ii]])
        for (q = 0; q < NL; q++) x[q] = RL;
        i = n;
        while (i & (NL - 1)) { i--; x[i & (NL - 1)] = put16(x[i & (NL - 1)], &p, ENT(i)); }
        while (i) { i -= NL; for (q = NL; q-- > 0;) x[q] = put16(x[q], &p, ENT(i + q)); }
#undef ENT
        memcpy(out + o, x, 4 * NL); o += 4 * NL;
        len = (uint32_t)((S->words + S->wcap - p) * 2);
        memcpy(out + o, &len, 4); o += 4; memcpy(out + o, p, len); o += len;
    }
    PROF_ADD(prof_e2)
    memcpy(out + o, raw, rawlen); o += rawlen; memset(out + o, 0, 8);
    PROF_ADD(prof_e3)
    return o;
}

static void FN(dec_block)(Scratch *S, const uint8_t *in, const uint8_t *R, const uint8_t *X, uint8_t *restrict T, size_t n)
{
    size_t i, o = 0; int mode = in[o++], c, s, j, u; uint16_t used; uint32_t len, x[NL]; const uint8_t *p, *raw; uint8_t map[256]; int q_, one = -1; uint8_t *restrict sym = S->sym; const Dec *restrict dt = S->dec;
    if (mode == 0) { int ncls = in[o++]; memset(map, ncls, 256); for (j = 0; j < ncls; j++) map[in[o++]] = (uint8_t)j; }
    else for (c = 0; c < 256; c++) map[c] = (uint8_t)(c & 63);
    memcpy(&used, in + o, 2); o += 2;
    for (u = 0; u < used; u++) {
        uint16_t k; Dec *d; uint16_t fq[NS]; int cum = 0, q; c = in[o++]; memcpy(&k, in + o, 2); o += 2; d = &S->dec[c]; memset(fq, 0, sizeof(fq));
        for (j = 0; j < k; j++) { s = in[o++]; memcpy(&fq[s], in + o, 2); o += 2; }
        for (s = 0; s < NS; s++) { d->fc[s] = (uint32_t)fq[s] | ((uint32_t)cum << 16); for (q = 0; q < fq[s]; q++) { d->slot[cum + q] = (uint8_t)s; if (MERGED && used == 1) S->mt[cum + q] = (uint32_t)s | ((uint32_t)fq[s] << 8) | ((uint32_t)q << 20); } cum += fq[s]; }
        one = c;
    }
    memcpy(x, in + o, 4 * NL); o += 4 * NL; memcpy(&len, in + o, 4); o += 4; p = in + o; raw = p + len; PROF_T0
#define TAB(ii) (&dt[map[mode ? (X ? X[ii] : 0u) : EF(FN(rd)(R, ii))]])
    if (MERGED && mode == 1 && used == 1 && map[X ? 255 : 0] == one && !X) {
        const uint32_t *restrict mt = S->mt;
        for (i = 0; i + NL <= n; i += NL) for (q_ = 0; q_ < NL; q_++) x[q_] = getm(x[q_], &p, mt, &sym[i + q_]);
        for (; i < n; i++) x[i & (NL - 1)] = getm(x[i & (NL - 1)], &p, mt, &sym[i]);
    } else {
        for (i = 0; i + NL <= n; i += NL) for (q_ = 0; q_ < NL; q_++) x[q_] = get16(x[q_], &p, TAB(i + q_), &sym[i + q_]);
        for (; i < n; i++) x[i & (NL - 1)] = get16(x[i & (NL - 1)], &p, TAB(i), &sym[i]);
    }
#undef TAB
    PROF_ADD(prof_d1)
    if (mode == 0) {
        size_t bp = 0;
#pragma clang loop vectorize(disable) interleave(disable)
        for (i = 0; i < n; i++) {
            uint32_t r = FN(rd)(R, i); unsigned L = sym[i], nz = L != 0, ln = L - nz; uint64_t w, z; int64_t d;
            memcpy(&w, raw + (bp >> 3), 8); z = ((uint64_t)nz << ln) | ((w >> (bp & 7)) & (((uint64_t)1 << ln) - 1)); bp += ln;
            d = (int64_t)(z >> 1) ^ -(int64_t)(z & 1);
            FN(wr)(T, i, FN(unord)(FN(ordv)(r) + d));
        }
    } else {
        int k = FD_W - 9;
        for (i = 0; i < n; i++) {
            uint32_t e = sym[i], v;
#if FD_W == 16
            v = raw[i];
#else
            memcpy(&v, raw + 3 * i, 4); v &= 0xFFFFFFu;
#endif
            FN(wr)(T, i, ((v & 1u) << (FD_W - 1)) | (e << k) | (v >> 1));
        }
    }
    PROF_ADD(prof_d2)
}
#undef UT
#undef ST
#undef MAGMASK
#undef ESHIFT
#undef RAWB
#undef EF
#undef FN
#undef CAT
#undef CAT_
#undef FD_W
