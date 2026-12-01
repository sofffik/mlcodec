/* fdl4 block coder, instantiated twice (FD_W = 16 and 32). Included by fdl4.c only.
 * Block modes:  0 = DELTA, rANS (compact)     1 = SINGLE, rANS (compact)
 *               2 = DELTA, prefix codes (fast) 3 = SINGLE, prefix codes (fast)
 * Fast modes: length-limited prefix code per class, code and raw bits of a value written together into one of NLF independent
 * bit streams (value i goes to stream i mod NLF), so decoding is one pass with NLF values in flight and no multiplication. */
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
#define SK (FD_W - 9)                     /* SINGLE: mantissa bits; raw field = SK + 1 bits (mantissa, sign) */

static inline uint32_t FN(rd)(const uint8_t *p, size_t i) { UT v; memcpy(&v, p + sizeof(UT) * i, sizeof(UT)); return v; }
static inline void FN(wr)(uint8_t *p, size_t i, uint32_t x) { UT v = (UT)x; memcpy(p + sizeof(UT) * i, &v, sizeof(UT)); }
/* sign-magnitude float bits <-> ordered whole number; written as a multiplication by the sign bit so that no branch can be generated */
static inline int64_t FN(ordv)(uint32_t u) { uint32_t v = u ^ (((u >> (FD_W - 1)) & 1u) * MAGMASK); return (int64_t)(ST)(UT)v; }
static inline uint32_t FN(unord)(int64_t o) { uint32_t v = (uint32_t)(UT)(ST)o; return (uint32_t)(UT)(v ^ (((v >> (FD_W - 1)) & 1u) * MAGMASK)); }

/* ---- fast profile: emit / read one block with prefix codes ---- */
static size_t FN(emit_fast)(Scratch *S, const uint8_t *T, const uint8_t *R, size_t n, uint8_t *out, size_t o, const uint8_t *map, int delta)
{
    size_t i, pos[NLF]; uint64_t acc[NLF]; unsigned nb[NLF]; int q; uint8_t *restrict ln[NLF]; const uint8_t *restrict sym = S->sym, *restrict cx = S->cx; const uint16_t (*restrict hc)[NS] = (const uint16_t (*)[NS])S->hc;
    for (q = 0; q < NLF; q++) { pos[q] = 0; acc[q] = 0; nb[q] = 0; ln[q] = S->lane[q]; }
#pragma clang loop vectorize(disable) interleave(disable)
    for (i = 0; i < n; i++) {
        unsigned L = sym[i], q2 = (unsigned)i & (NLF - 1), c = hc[map[cx[i]]][L], cl = c >> 12, rl; uint64_t rawv, fld;
        if (delta) {
            uint32_t t = FN(rd)(T, i), r = FN(rd)(R, i); int64_t d = FN(ordv)(t) - FN(ordv)(r); uint64_t z = ((uint64_t)d << 1) ^ (uint64_t)(d >> 63);
            rl = L - (L != 0); rawv = z & (((uint64_t)1 << rl) - 1);
        } else {
            uint32_t t = FN(rd)(T, i); rl = SK + 1; rawv = ((uint64_t)(t & ((1u << SK) - 1)) << 1) | (t >> (FD_W - 1));
        }
        fld = (uint64_t)(c & 0xFFF) | (rawv << cl);
        acc[q2] |= fld << nb[q2]; nb[q2] += cl + rl; memcpy(ln[q2] + pos[q2], &acc[q2], 8); pos[q2] += nb[q2] >> 3; acc[q2] >>= (nb[q2] & 56); nb[q2] &= 7;
    }
    for (q = 0; q < NLF; q++) { uint32_t l32; if (nb[q]) { memcpy(ln[q] + pos[q], &acc[q], 8); pos[q]++; } l32 = (uint32_t)pos[q]; memcpy(out + o + 4 * q, &l32, 4); }
    o += 4 * NLF;
    for (q = 0; q < NLF; q++) { memcpy(out + o, ln[q], pos[q]); o += pos[q]; }
    memset(out + o, 0, 8);
    return o;
}
static int FN(read_fast)(Scratch *S, const uint8_t *in, size_t blen, const uint8_t *R, uint8_t *restrict T, size_t n, const uint8_t *map, int delta)
{
    size_t i, bp[NLF], lim[NLF], bad = 0; const uint8_t *lp[NLF]; int q; const uint16_t (*restrict ht)[1 << HMAXD] = (const uint16_t (*)[1 << HMAXD])S->htd; uint32_t l32; size_t at = 4 * NLF;
    if (blen < at) return 1;
    for (q = 0; q < NLF; q++) { memcpy(&l32, in + 4 * q, 4); if (l32 > blen - at) return 1; lp[q] = in + at; at += l32; bp[q] = 0; lim[q] = (size_t)l32 * 8; }
    if (delta) {
#pragma clang loop vectorize(disable) interleave(disable)
        for (i = 0; i + NLF <= n; i += NLF) {
            for (q = 0; q < NLF; q++) {
                uint32_t r = FN(rd)(R, i + q); uint64_t w, z; unsigned e, cl, L, nz, rl; int64_t d;
                memcpy(&w, lp[q] + (bp[q] >> 3), 8); w >>= (bp[q] & 7);
                e = ht[map[EF(r)]][w & ((1u << HMAXD) - 1)]; cl = e >> 8; L = e & 255; nz = L != 0; rl = L - nz;
                z = ((uint64_t)nz << rl) | ((w >> cl) & (((uint64_t)1 << rl) - 1)); bp[q] += cl + rl; bad |= (size_t)(bp[q] > lim[q]);
                d = (int64_t)(z >> 1) ^ -(int64_t)(z & 1);
                FN(wr)(T, i + q, FN(unord)(FN(ordv)(r) + d));
            }
            if (bad) return 1;
        }
        for (; i < n; i++) {
            uint32_t r = FN(rd)(R, i); uint64_t w, z; unsigned e, cl, L, nz, rl; int64_t d; q = (int)(i & (NLF - 1));
            if (bp[q] > lim[q]) return 1;
            memcpy(&w, lp[q] + (bp[q] >> 3), 8); w >>= (bp[q] & 7);
            e = ht[map[EF(r)]][w & ((1u << HMAXD) - 1)]; cl = e >> 8; L = e & 255; nz = L != 0; rl = L - nz;
            z = ((uint64_t)nz << rl) | ((w >> cl) & (((uint64_t)1 << rl) - 1)); bp[q] += cl + rl;
            d = (int64_t)(z >> 1) ^ -(int64_t)(z & 1);
            FN(wr)(T, i, FN(unord)(FN(ordv)(r) + d));
        }
    } else {
        const uint16_t *restrict h0 = S->ht0;
#pragma clang loop vectorize(disable) interleave(disable)
        for (i = 0; i + NLF <= n; i += NLF) {
            for (q = 0; q < NLF; q++) {
                uint64_t w; unsigned e, cl; uint32_t v;
                memcpy(&w, lp[q] + (bp[q] >> 3), 8); w >>= (bp[q] & 7);
                e = h0[w & ((1u << HMAXS) - 1)]; cl = e >> 8; v = (uint32_t)(w >> cl) & ((1u << (SK + 1)) - 1); bp[q] += cl + SK + 1; bad |= (size_t)(bp[q] > lim[q]);
                FN(wr)(T, i + q, ((v & 1u) << (FD_W - 1)) | ((e & 255u) << SK) | (v >> 1));
            }
            if (bad) return 1;
        }
        for (; i < n; i++) {
            uint64_t w; unsigned e, cl; uint32_t v; q = (int)(i & (NLF - 1));
            if (bp[q] > lim[q]) return 1;
            memcpy(&w, lp[q] + (bp[q] >> 3), 8); w >>= (bp[q] & 7);
            e = h0[w & ((1u << HMAXS) - 1)]; cl = e >> 8; v = (uint32_t)(w >> cl) & ((1u << (SK + 1)) - 1); bp[q] += cl + SK + 1;
            FN(wr)(T, i, ((v & 1u) << (FD_W - 1)) | ((e & 255u) << SK) | (v >> 1));
        }
    }
    for (q = 0; q < NLF; q++) if (bp[q] > lim[q]) return 1;
    return 0;
}

#if FD_W == 16
/* ---- turbo profile, 16-bit values: one coded byte and one raw byte per value ----
 * mode 4 (DELTA): z = zigzag(ord(t) - ord(r)); low byte of z raw; high part (z >> 8, 255 = escape) prefix-coded per class of r.
 * mode 5 (SINGLE): low byte of the value raw; high byte prefix-coded with one table.
 * Codes go to NLF streams (value i to stream i mod NLF), 4 codes per refill; values are rebuilt in a separate, vectorisable loop. */
static size_t emit_codes(Scratch *S, size_t n, uint8_t *out, size_t o, const uint8_t *map)
{
    size_t i, pos[NLF]; uint64_t acc[NLF]; unsigned nb[NLF]; int q; uint8_t *restrict ln[NLF]; const uint8_t *restrict sym = S->sym, *restrict cx = S->cx; const uint16_t (*restrict hc)[NS] = (const uint16_t (*)[NS])S->hc;
    for (q = 0; q < NLF; q++) { pos[q] = 0; acc[q] = 0; nb[q] = 0; ln[q] = S->lane[q]; }
    for (i = 0; i + NLF <= n; i += NLF)
        for (q = 0; q < NLF; q++) {
            unsigned c = hc[map[cx[i + q]]][sym[i + q]];
            acc[q] |= (uint64_t)(c & 0xFFF) << nb[q]; nb[q] += c >> 12; memcpy(ln[q] + pos[q], &acc[q], 8); pos[q] += nb[q] >> 3; acc[q] >>= (nb[q] & 56); nb[q] &= 7;
        }
    for (; i < n; i++) {
        unsigned c = hc[map[cx[i]]][sym[i]]; q = (int)(i & (NLF - 1));
        acc[q] |= (uint64_t)(c & 0xFFF) << nb[q]; nb[q] += c >> 12; memcpy(ln[q] + pos[q], &acc[q], 8); pos[q] += nb[q] >> 3; acc[q] >>= (nb[q] & 56); nb[q] &= 7;
    }
    for (q = 0; q < NLF; q++) { uint32_t l32; if (nb[q]) { memcpy(ln[q] + pos[q], &acc[q], 8); pos[q]++; } l32 = (uint32_t)pos[q]; memcpy(out + o + 4 * q, &l32, 4); }
    o += 4 * NLF;
    for (q = 0; q < NLF; q++) { memcpy(out + o, ln[q], pos[q]); o += pos[q]; }
    return o;
}
/* reads n codes into S->sym; *used = bytes consumed (stream sizes + streams); returns non-zero on a bad stream. R = NULL: one table */
static int read_codes(Scratch *S, const uint8_t *in, size_t blen, size_t *used_out, const uint8_t *R, size_t n, const uint8_t *map, int tbits)
{
    size_t i, bp[NLF], lim[NLF], bad = 0, at = 4 * NLF; const uint8_t *lp[NLF]; int q, k; const uint16_t (*restrict ht)[1 << HMAXT] = (const uint16_t (*)[1 << HMAXT])S->htt; const uint16_t *restrict h0 = S->ht0; uint32_t l32, mask = (1u << tbits) - 1; uint8_t *restrict sym = S->sym;
    if (blen < at) return 1;
    for (q = 0; q < NLF; q++) { memcpy(&l32, in + 4 * q, 4); if (l32 > blen - at) return 1; lp[q] = in + at; at += l32; bp[q] = 0; lim[q] = (size_t)l32 * 8; }
#define TB(ii) (R ? ht[map[EF(rd16(R, ii))]] : h0)
    /* four streams at a time, symbol by symbol across the streams, so four independent dependency chains are in flight */
    for (i = 0; i + 4 * NLF <= n; i += 4 * NLF) {
        for (q = 0; q < NLF; q += 4) {
            uint64_t w[4]; unsigned used[4] = { 0, 0, 0, 0 }, e; int j;
            for (j = 0; j < 4; j++) { memcpy(&w[j], lp[q + j] + (bp[q + j] >> 3), 8); w[j] >>= (bp[q + j] & 7); }
            for (k = 0; k < 4; k++)
                for (j = 0; j < 4; j++) { size_t ii = i + (size_t)k * NLF + (size_t)(q + j); e = TB(ii)[w[j] & mask]; sym[ii] = (uint8_t)e; w[j] >>= (e >> 8); used[j] += e >> 8; }
            for (j = 0; j < 4; j++) { bp[q + j] += used[j]; bad |= (size_t)(bp[q + j] > lim[q + j]); }
        }
        if (bad) return 1;
    }
    for (; i < n; i++) { uint64_t w; unsigned e; q = (int)(i & (NLF - 1)); if (bp[q] > lim[q]) return 1; memcpy(&w, lp[q] + (bp[q] >> 3), 8); w >>= (bp[q] & 7); e = TB(i)[w & mask]; sym[i] = (uint8_t)e; bp[q] += e >> 8; }
#undef TB
    for (q = 0; q < NLF; q++) if (bp[q] > lim[q]) return 1;
    *used_out = at; return 0;
}
/* one block in the turbo layout */
static size_t enc_turbo16(Scratch *S, const uint8_t *T, const uint8_t *R, size_t n, uint8_t *out)
{
    size_t i, o = 0, nesc = 0; int c, s, j, ncls = 0, k; uint8_t *restrict sym = S->sym, *restrict cx = S->cx, *restrict low = S->tmp; uint8_t map[256]; uint64_t bd = 0, bs = 0; uint32_t *restrict esc = (uint32_t *)S->words;
    uint32_t (*restrict hT)[NC][NS] = S->hT; uint8_t lens[MAXOWNT + 1][NS], lens1[NS];
    memset(S->hs[0], 0, sizeof(S->hs[0]));
    for (i = 0; i < n; i += 8) S->hs[0][0][rd16(T, i) >> 8]++;                              /* sampled cost of SINGLE: high byte of the value */
    bs = 8 * huff_lengths(S->hs[0][0], NS, HMAXS, lens1);
    if (R) {
        memset(S->hT, 0, sizeof(S->hT));
        for (i = 0; i < n; i++) {
            uint32_t t = rd16(T, i), r = rd16(R, i); int32_t d = (int32_t)ordv16(t) - (int32_t)ordv16(r); uint32_t z = ((uint32_t)d << 1) ^ (uint32_t)(d >> 31), h = z >> 8, e = EF(r);
            h = h > 254 ? 255 : h; sym[i] = (uint8_t)h; cx[i] = (uint8_t)e; low[i] = (uint8_t)z; hT[i & 3][e][h]++;
        }
        {
            uint64_t tot[NC]; int own[MAXOWNT];
            for (c = 0; c < NC; c++) { tot[c] = 0; for (s = 0; s < NS; s++) { S->hT[0][c][s] += S->hT[1][c][s] + S->hT[2][c][s] + S->hT[3][c][s]; tot[c] += S->hT[0][c][s]; } }
            for (k = 0; k < MAXOWNT; k++) { int best = -1; for (c = 0; c < NC; c++) if (tot[c] && (best < 0 || tot[c] > tot[best])) best = c; if (best < 0) break; own[k] = best; tot[best] = 0; }
            ncls = k; memset(map, ncls, 256);
            for (j = 0; j < ncls; j++) map[own[j]] = (uint8_t)j;
            memset(S->hm2, 0, sizeof(S->hm2));
            for (c = 0; c < NC; c++) for (s = 0; s < NS; s++) S->hm2[map[c]][s] += S->hT[0][c][s];
            for (c = 0; c <= ncls; c++) bd += huff_lengths(S->hm2[c], NS, HMAXT, lens[c]);
            nesc = S->hm2[0][255]; for (c = 1; c <= ncls; c++) nesc += S->hm2[c][255];
            if (bd + 32 * (uint64_t)nesc <= bs) {
                out[o++] = 4; out[o++] = (uint8_t)ncls; for (j = 0; j < ncls; j++) out[o++] = (uint8_t)own[j];
                for (c = 0; c <= ncls; c++) { memcpy(out + o, lens[c], NS); o += NS; huff_codes(lens[c], NS, S->hc[c]); }
                { uint32_t ne = (uint32_t)nesc; memcpy(out + o, &ne, 4); o += 4; }
                o = emit_codes(S, n, out, o, map);
                memcpy(out + o, low, n); o += n;
                if (nesc) { size_t q = 0; for (i = 0; i < n; i++) if (sym[i] == 255) { uint32_t t = rd16(T, i), r = rd16(R, i); int32_t d = (int32_t)ordv16(t) - (int32_t)ordv16(r); esc[q++] = ((uint32_t)d << 1) ^ (uint32_t)(d >> 31); } memcpy(out + o, esc, 4 * q); o += 4 * q; }
                memset(out + o, 0, 8); return o;
            }
        }
    }
    memset(S->hs, 0, sizeof(S->hs)); memset(map, 0, 256);
    { uint32_t (*restrict hs)[64][NS] = S->hs;
      for (i = 0; i < n; i++) { uint32_t t = rd16(T, i); sym[i] = (uint8_t)(t >> 8); cx[i] = 0; low[i] = (uint8_t)t; hs[i & 3][0][t >> 8]++; } }
    for (s = 0; s < NS; s++) S->hs[0][0][s] += S->hs[1][0][s] + S->hs[2][0][s] + S->hs[3][0][s];
    huff_lengths(S->hs[0][0], NS, HMAXS, lens1); huff_codes(lens1, NS, S->hc[0]);
    out[o++] = 5; memcpy(out + o, lens1, NS); o += NS;
    o = emit_codes(S, n, out, o, map); memcpy(out + o, low, n); o += n; memset(out + o, 0, 8);
    return o;
}
static int dec_turbo16(Scratch *S, const uint8_t *in, size_t blen, const uint8_t *R, uint8_t *restrict T, size_t n, int mode)
{
    size_t i, o = 0, used; int c, j; uint8_t map[256]; const uint8_t *low; const uint8_t *restrict sym = S->sym;
    if (mode == 4) {
        int ncls; uint32_t ne;
        if (!R || blen < 1) return 1;
        ncls = in[o++]; if (ncls > MAXOWNT || blen < o + (size_t)ncls + (size_t)(ncls + 1) * NS + 4) return 1;
        memset(map, ncls, 256); for (j = 0; j < ncls; j++) map[in[o++]] = (uint8_t)j;
        for (c = 0; c <= ncls; c++) { huff_table(in + o, NS, HMAXT, S->htt[c]); o += NS; }
        memcpy(&ne, in + o, 4); o += 4;
        if (read_codes(S, in + o, blen - o, &used, R, n, map, HMAXT)) return 1;
        o += used; if (blen - o < n || (blen - o - n) / 4 < ne) return 1;
        low = in + o;
        for (i = 0; i < n; i++) {
            uint32_t r = rd16(R, i), z = ((uint32_t)sym[i] << 8) | low[i]; int32_t d = (int32_t)(z >> 1) ^ -(int32_t)(z & 1);
            wr16(T, i, unord16((int64_t)((int32_t)ordv16(r) + d)));
        }
        if (ne) { const uint8_t *ep = low + n; uint32_t left = ne; for (i = 0; i < n && left; i++) if (sym[i] == 255) { uint32_t r = rd16(R, i), z; int32_t d; memcpy(&z, ep, 4); ep += 4; left--; d = (int32_t)(z >> 1) ^ -(int32_t)(z & 1); wr16(T, i, unord16((int64_t)((int32_t)ordv16(r) + d))); } }
    } else {
        if (blen < NS) return 1;
        memset(map, 0, 256); huff_table(in + o, NS, HMAXS, S->ht0); o += NS;
        if (read_codes(S, in + o, blen - o, &used, NULL, n, map, HMAXS)) return 1;
        o += used; if (blen - o < n) return 1;
        low = in + o;
        for (i = 0; i < n; i++) wr16(T, i, ((uint32_t)sym[i] << 8) | low[i]);
    }
    return 0;
}
#endif

static size_t FN(enc_block)(Scratch *S, const uint8_t *T, const uint8_t *R, size_t n, uint8_t *out)
{
#if FD_W == 16
    if (S->level == 2) return enc_turbo16(S, T, R, n, out);
#endif
    {
    size_t i, o = 0, rawlen = 0; int mode = 1, c, s, l, nctx, j, ncls = 0; uint8_t *restrict raw = S->tmp, *restrict sym = S->sym, *restrict cx = S->cx; uint16_t f[NS], used = 0; size_t up;
    uint8_t map[256]; uint64_t cd = 0, cs = 0, rawbits = 0; int fast = S->level != 1;
    if (R) {
        uint32_t (*restrict hd)[NC][NSD] = S->hd;
        memset(S->hd, 0, sizeof(S->hd)); memset(S->hs[0], 0, sizeof(S->hs[0]));
#pragma clang loop vectorize(disable) interleave(disable)
        for (i = 0; i < n; i++) {
            uint32_t t = FN(rd)(T, i), r = FN(rd)(R, i); int64_t d = FN(ordv)(t) - FN(ordv)(r); uint64_t z = ((uint64_t)d << 1) ^ (uint64_t)(d >> 63);
            unsigned L = (unsigned)(64 - __builtin_clzll(z | 1)) - (unsigned)(z == 0), e = EF(r);
            sym[i] = (uint8_t)L; cx[i] = (uint8_t)e; hd[i & 3][e][L]++;
        }
        for (i = 0; i < n; i += 16) S->hs[0][0][EF(FN(rd)(T, i))]++;
        for (c = 0; c < NC; c++) {
            for (s = 0; s < NSD; s++) { S->hd[0][c][s] += S->hd[1][c][s] + S->hd[2][c][s] + S->hd[3][c][s]; rawbits += (uint64_t)S->hd[0][c][s] * (unsigned)(s - (s != 0)); }
            cd += cost_row(S->hd[0][c], NSD);
        }
        cs = cost_row(S->hs[0][0], NS);
        mode = (cd >> 16) + rawbits <= 16 * (cs >> 16) + (uint64_t)n * (SK + 1) ? 0 : 1;
    }
    if (mode == 0) {
        /* at most MAXOWN exponent classes get a table of their own (the most frequent); all others share one */
        uint64_t tot[NC]; int own[MAXOWN], k;
        for (c = 0; c < NC; c++) { tot[c] = 0; for (s = 0; s < NSD; s++) tot[c] += S->hd[0][c][s]; }
        for (k = 0; k < MAXOWN; k++) { int best = -1; for (c = 0; c < NC; c++) if (tot[c] && (best < 0 || tot[c] > tot[best])) best = c; if (best < 0) break; own[k] = best; tot[best] = 0; }
        ncls = k; memset(map, ncls, 256);
        for (j = 0; j < ncls; j++) map[own[j]] = (uint8_t)j;
        memset(S->hm, 0, sizeof(S->hm));
        for (c = 0; c < NC; c++) for (s = 0; s < NSD; s++) S->hm[map[c]][s] += S->hd[0][c][s];
        if (fast) {
            uint64_t hb = 0; uint8_t lens[MAXOWN + 1][NSD];
            for (c = 0; c <= ncls; c++) hb += huff_lengths(S->hm[c], NSD, HMAXD, lens[c]);
            if ((hb + rawbits) * 100 <= ((cd >> 16) + rawbits) * 103) {          /* prefix codes cost at most 3% more than the compact coder: take the fast mode */
                out[o++] = 2; out[o++] = (uint8_t)ncls; for (j = 0; j < ncls; j++) out[o++] = (uint8_t)own[j];
                for (c = 0; c <= ncls; c++) { memcpy(out + o, lens[c], NSDW); o += NSDW; huff_codes(lens[c], NSD, S->hc[c]); }
                return FN(emit_fast)(S, T, R, n, out, o, map, 1);
            }
        }
        {   /* compact DELTA: raw bits now */
            uint64_t acc = 0; unsigned nb = 0; size_t pos = 0;
#pragma clang loop vectorize(disable) interleave(disable)
            for (i = 0; i < n; i++) {
                uint32_t t = FN(rd)(T, i), r = FN(rd)(R, i); int64_t d = FN(ordv)(t) - FN(ordv)(r); uint64_t z = ((uint64_t)d << 1) ^ (uint64_t)(d >> 63); unsigned L = sym[i], len = L - (L != 0);
                acc |= (z & (((uint64_t)1 << len) - 1)) << nb; nb += len; memcpy(raw + pos, &acc, 8); pos += nb >> 3; acc >>= (nb & 56); nb &= 7;
            }
            if (nb) { memcpy(raw + pos, &acc, 8); pos++; }
            rawlen = pos;
        }
        out[o++] = 0; out[o++] = (uint8_t)ncls; for (j = 0; j < ncls; j++) out[o++] = (uint8_t)own[j];
        nctx = ncls + 1; l = NSD;
    } else {
        uint32_t (*restrict hs)[64][NS] = S->hs;
        memset(S->hs, 0, sizeof(S->hs));
        for (i = 0; i < n; i++) { uint32_t e = EF(FN(rd)(T, i)); sym[i] = (uint8_t)e; cx[i] = 0; hs[i & 3][0][e]++; }
        for (s = 0; s < NS; s++) S->hs[0][0][s] += S->hs[1][0][s] + S->hs[2][0][s] + S->hs[3][0][s];
        memset(map, 0, 256);
        if (fast) {
            uint8_t lens[NS]; uint64_t hb = huff_lengths(S->hs[0][0], NS, HMAXS, lens), rb = cost_row(S->hs[0][0], NS) >> 16;
            if (hb * 100 <= rb * 103 + (uint64_t)n) {                             /* within 3% of the compact coder (plus 1 bit per 100 values of slack) */
                out[o++] = 3; memcpy(out + o, lens, NS); o += NS; huff_codes(lens, NS, S->hc[0]);
                return FN(emit_fast)(S, T, NULL, n, out, o, map, 0);
            }
        }
        {
            uint32_t mm = (1u << SK) - 1;
            for (i = 0; i < n; i++) {
                uint32_t t = FN(rd)(T, i), v = ((t & mm) << 1) | (t >> (FD_W - 1));
#if FD_W == 16
                raw[i] = (uint8_t)v;
#else
                memcpy(raw + 3 * i, &v, 4);
#endif
            }
            rawlen = n * RAWB;
        }
        out[o++] = 1; nctx = 1; l = NS;
    }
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
    memcpy(out + o, raw, rawlen); o += rawlen; memset(out + o, 0, 8);
    return o;
    }
}

static int FN(dec_block)(Scratch *S, const uint8_t *in, size_t blen, const uint8_t *R, uint8_t *restrict T, size_t n)
{
    size_t i, o = 0; int mode, c, s, j, u, q_, one = -1; uint16_t used; uint32_t len, x[NL]; const uint8_t *p, *pend, *raw; uint8_t map[256]; uint8_t *restrict sym = S->sym; const Dec *restrict dt = S->dec;
    if (blen < 1) return 1;
    mode = in[o++];
#if FD_W == 16
    if (mode == 4 || mode == 5) return dec_turbo16(S, in + 1, blen - 1, R, T, n, mode);
#endif
    if (mode > 3 || ((mode == 0 || mode == 2) && !R)) return 1;
    if (mode == 0 || mode == 2) {
        int ncls; if (blen < o + 1) return 1;
        ncls = in[o++]; if (ncls > MAXOWN || blen < o + (size_t)ncls) return 1;
        memset(map, ncls, 256); for (j = 0; j < ncls; j++) map[in[o++]] = (uint8_t)j;
        if (mode == 2) {
            if (blen < o + (size_t)(ncls + 1) * NSDW) return 1;
            for (c = 0; c <= ncls; c++) { huff_table(in + o, NSDW, HMAXD, S->htd[c]); o += NSDW; }
            return FN(read_fast)(S, in + o, blen - o, R, T, n, map, 1);
        }
    } else memset(map, 0, 256);
    if (mode == 3) { if (blen < o + NS) return 1; huff_table(in + o, NS, HMAXS, S->ht0); o += NS; return FN(read_fast)(S, in + o, blen - o, NULL, T, n, map, 0); }
    if (blen < o + 2) return 1;
    memcpy(&used, in + o, 2); o += 2;
    for (u = 0; u < used; u++) {
        uint16_t k; Dec *d; uint16_t fq[NS]; uint32_t cum = 0, tot = 0; int q;
        if (blen < o + 3) return 1;
        c = in[o++]; memcpy(&k, in + o, 2); o += 2;
        if (c > (mode ? 0 : MAXOWN) || k > NS || blen < o + (size_t)k * 3) return 1;
        d = &S->dec[c]; memset(fq, 0, sizeof(fq));
        for (j = 0; j < k; j++) { s = in[o++]; memcpy(&fq[s], in + o, 2); o += 2; if (!mode && s >= NSDW) return 1; }
        for (s = 0; s < NS; s++) tot += fq[s];
        if (tot != TOT) return 1;                               /* the table must cover the whole range, or symbols would be undefined */
        for (s = 0; s < NS; s++) { d->fc[s] = (uint32_t)fq[s] | (cum << 16); for (q = 0; q < fq[s]; q++) { d->slot[cum + q] = (uint8_t)s; if (MERGED && used == 1) S->mt[cum + q] = (uint32_t)s | ((uint32_t)fq[s] << 8) | ((uint32_t)q << 20); } cum += fq[s]; }
        one = c;
    }
    if (!mode) { int ncls = map[255] > map[0] ? map[255] : map[0]; (void)ncls; }
    if (blen < o + 4 * NL + 4) return 1;
    memcpy(x, in + o, 4 * NL); o += 4 * NL; memcpy(&len, in + o, 4); o += 4;
    if (len > blen - o) return 1;
    p = in + o; pend = p + len; raw = pend;
    if (!used) return 1;
    if (!mode) { for (j = 0; j < 256; j++) if (S->decok[map[j]] != S->epoch) break; }
#define TAB(ii) (&dt[map[mode ? 0u : EF(FN(rd)(R, ii))]])
    if (MERGED && mode == 1 && used == 1 && one == 0) {
        const uint32_t *restrict mt = S->mt;
        for (i = 0; i + NL <= n; i += NL) { for (q_ = 0; q_ < NL; q_++) x[q_] = getm(x[q_], &p, mt, &sym[i + q_]); if (p > pend) return 1; }
        for (; i < n; i++) { if (p > pend) return 1; x[i & (NL - 1)] = getm(x[i & (NL - 1)], &p, mt, &sym[i]); }
    } else {
        for (i = 0; i + NL <= n; i += NL) { for (q_ = 0; q_ < NL; q_++) x[q_] = get16(x[q_], &p, TAB(i + q_), &sym[i + q_]); if (p > pend) return 1; }
        for (; i < n; i++) { if (p > pend) return 1; x[i & (NL - 1)] = get16(x[i & (NL - 1)], &p, TAB(i), &sym[i]); }
    }
#undef TAB
    if (p > pend) return 1;
    if (mode == 0) {
        size_t bp = 0, bits = 0;
        for (i = 0; i < n; i++) bits += (size_t)sym[i] - (size_t)(sym[i] != 0);      /* raw bits this block will read: must fit in what is left */
        if ((bits + 7) / 8 > blen - (size_t)(raw - in)) return 1;
#pragma clang loop vectorize(disable) interleave(disable)
        for (i = 0; i < n; i++) {
            uint32_t r = FN(rd)(R, i); unsigned L = sym[i], nz = L != 0, ln = L - nz; uint64_t w, z; int64_t d;
            memcpy(&w, raw + (bp >> 3), 8); z = ((uint64_t)nz << ln) | ((w >> (bp & 7)) & (((uint64_t)1 << ln) - 1)); bp += ln;
            d = (int64_t)(z >> 1) ^ -(int64_t)(z & 1);
            FN(wr)(T, i, FN(unord)(FN(ordv)(r) + d));
        }
    } else {
        if (blen - (size_t)(raw - in) < n * RAWB) return 1;
        for (i = 0; i < n; i++) {
            uint32_t e = sym[i], v;
#if FD_W == 16
            v = raw[i];
#else
            memcpy(&v, raw + 3 * i, 4); v &= 0xFFFFFFu;
#endif
            FN(wr)(T, i, ((v & 1u) << (FD_W - 1)) | (e << SK) | (v >> 1));
        }
    }
    return 0;
}
#undef UT
#undef ST
#undef MAGMASK
#undef ESHIFT
#undef RAWB
#undef EF
#undef SK
#undef FN
#undef CAT
#undef CAT_
#undef FD_W
