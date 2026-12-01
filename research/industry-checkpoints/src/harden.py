"""Decoder hardening: every block decoder gets the block length, checks what it parses, checks stream positions while decoding
and returns non-zero on any inconsistency instead of reading outside the block (beyond a few bytes of slack that the caller
guarantees by decoding the last block from a padded copy)."""
D = "C:/tmp/industry/checkpoints/src/"
s = open(D + "fdl4_tpl.h").read()
def cut(s, start, end, new):
    a = s.index(start); b = s.index(end, a); return s[:a] + new + s[b:]

READ_FAST = r'''static int FN(read_fast)(Scratch *S, const uint8_t *in, size_t blen, const uint8_t *R, uint8_t *restrict T, size_t n, const uint8_t *map, int delta)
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

'''
s = cut(s, "static void FN(read_fast)(", "#if FD_W == 16\n/* ---- turbo profile", READ_FAST)

READ_CODES = r'''/* reads n codes into S->sym; *used = bytes consumed (stream sizes + streams); returns non-zero on a bad stream. R = NULL: one table */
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
'''
s = cut(s, "/* reads n codes into S->sym; returns the address after the streams.", "/* one block in the turbo layout */", READ_CODES)

DEC_TURBO = r'''static int dec_turbo16(Scratch *S, const uint8_t *in, size_t blen, const uint8_t *R, uint8_t *restrict T, size_t n, int mode)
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
'''
s = cut(s, "static void dec_turbo16(", "#endif\n\nstatic size_t FN(enc_block)", DEC_TURBO)

DEC_BLOCK = r'''static int FN(dec_block)(Scratch *S, const uint8_t *in, size_t blen, const uint8_t *R, uint8_t *restrict T, size_t n)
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
'''
s = cut(s, "static void FN(dec_block)(", "#undef UT", DEC_BLOCK)
open(D + "fdl4_tpl.h", "w").write(s); print("template hardened")
