"""Prototype patch (applied to a COPY of the codec source): block mode 5 = compact DELTA with a wider symbol.
   flip = sign(t) != sign(r); z = zigzag(magnitude(t) - magnitude(r)); symbol = flip * XH + s, s = 4 * sh + (z >> sh),
   sh = bit length of (z | 4) - 3 (so s = z when z < 4, otherwise the bit length and the two bits below the leading one);
   the sh low bits of z are raw. Context: exponent class of r, as before. Tables: symbol list or bitmap + 11-bit frequencies."""
import sys
d = sys.argv[1]
def sub(path, old, new):
    t = open(path, encoding="utf-8", newline="").read(); assert t.count(old) == 1, (path, old[:60], t.count(old)); open(path, "w", encoding="utf-8", newline="").write(t.replace(old, new))
sub(d + "/fdl4.c", "typedef struct { uint32_t hd[4][NC][NSD], hs[4][64][NS], hm[MAXOWN + 1][NSD];", "typedef struct { uint32_t hx[2][NC][NS], hmx[MAXOWN + 1][NS]; uint32_t hd[4][NC][NSD], hs[4][64][NS], hm[MAXOWN + 1][NSD];")
X = r'''
/* ---- prototype, mode 5: compact DELTA with a wider symbol (sign flip, bit length, two bits below the leading one) ---- */
#define XSH (FD_W == 16 ? 6 : 7)
#define XH (1u << XSH)
static size_t FN(enc_block_x)(Scratch *S, const uint8_t *T, const uint8_t *R, size_t n, uint8_t *out)
{
    size_t i, o = 0, rawlen, up; int c, s, j, ncls, k; uint8_t *restrict raw = S->tmp, *restrict sym = S->sym, *restrict cx = S->cx; uint16_t f[NS], used = 0;
    uint8_t map[256]; uint64_t cd = 0, cs, rawbits = 0, tot[NC]; int own[MAXOWN]; uint32_t (*restrict hx)[NC][NS] = S->hx;
    memset(S->hx, 0, sizeof(S->hx)); memset(S->hs[0], 0, sizeof(S->hs[0]));
#pragma clang loop vectorize(disable) interleave(disable)
    for (i = 0; i < n; i++) {
        uint32_t t = FN(rd)(T, i), r = FN(rd)(R, i), fl = (t ^ r) >> (FD_W - 1);
        int64_t d = (int64_t)(t & MAGMASK) - (int64_t)(r & MAGMASK); uint64_t z = ((uint64_t)d << 1) ^ (uint64_t)(d >> 63);
        unsigned sh = (unsigned)(61 - __builtin_clzll(z | 4)), sv = (4 * sh + (unsigned)(z >> sh)) | (fl << XSH), e = EF(r);
        sym[i] = (uint8_t)sv; cx[i] = (uint8_t)e; hx[i & 1][e][sv]++;
    }
    for (i = 0; i < n; i += 16) S->hs[0][0][EF(FN(rd)(T, i))]++;
    for (c = 0; c < NC; c++) {
        for (s = 0; s < NS; s++) { uint32_t v = S->hx[0][c][s] += S->hx[1][c][s]; unsigned q = ((unsigned)s & (XH - 1)) >> 2; rawbits += (uint64_t)v * (q ? q - 1 : 0); }
        cd += cost_row(S->hx[0][c], NS);
    }
    cs = cost_row(S->hs[0][0], NS);
    if ((cd >> 16) + rawbits > 16 * (cs >> 16) + (uint64_t)n * (SK + 1)) return 0;        /* coding without the reference is smaller */
    for (c = 0; c < NC; c++) { tot[c] = 0; for (s = 0; s < NS; s++) tot[c] += S->hx[0][c][s]; }
    for (k = 0; k < MAXOWN; k++) { int best = -1; for (c = 0; c < NC; c++) if (tot[c] && (best < 0 || tot[c] > tot[best])) best = c; if (best < 0) break; own[k] = best; tot[best] = 0; }
    ncls = k; memset(map, ncls, 256);
    for (j = 0; j < ncls; j++) map[own[j]] = (uint8_t)j;
    memset(S->hmx, 0, sizeof(S->hmx));
    for (c = 0; c < NC; c++) for (s = 0; s < NS; s++) S->hmx[map[c]][s] += S->hx[0][c][s];
    {
        uint64_t acc = 0; unsigned nb = 0; size_t pos = 0;
#pragma clang loop vectorize(disable) interleave(disable)
        for (i = 0; i < n; i++) {
            uint32_t t = FN(rd)(T, i), r = FN(rd)(R, i); int64_t d = (int64_t)(t & MAGMASK) - (int64_t)(r & MAGMASK); uint64_t z = ((uint64_t)d << 1) ^ (uint64_t)(d >> 63);
            unsigned q = ((unsigned)sym[i] & (XH - 1)) >> 2, len = q ? q - 1 : 0;
            acc |= (z & (((uint64_t)1 << len) - 1)) << nb; nb += len; memcpy(raw + pos, &acc, 8); pos += nb >> 3; acc >>= (nb & 56); nb &= 7;
        }
        if (nb) { memcpy(raw + pos, &acc, 8); pos++; }
        rawlen = pos;
    }
    out[o++] = 5; out[o++] = (uint8_t)ncls; for (j = 0; j < ncls; j++) out[o++] = (uint8_t)own[j];
    up = o; o += 2;
    for (c = 0; c <= ncls; c++) {
        int kk = 0; uint64_t acc = 0; unsigned nb = 0;
        if (!normalise(S->hmx[c], NS, f)) continue;
        build_enc(S, c, f, NS); used++; out[o++] = (uint8_t)c;
        for (s = 0; s < NS; s++) kk += f[s] != 0;
        if (kk <= NS / 8) { out[o++] = 0; out[o++] = (uint8_t)(kk - 1); for (s = 0; s < NS; s++) if (f[s]) out[o++] = (uint8_t)s; }
        else { out[o++] = 1; memset(out + o, 0, NS / 8); for (s = 0; s < NS; s++) if (f[s]) out[o + (s >> 3)] |= (uint8_t)(1u << (s & 7)); o += NS / 8; }
        for (s = 0; s < NS; s++) if (f[s]) { acc |= (uint64_t)(f[s] - 1u) << nb; nb += 11; while (nb >= 8) { out[o++] = (uint8_t)acc; acc >>= 8; nb -= 8; } }
        if (nb) out[o++] = (uint8_t)acc;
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
static int FN(dec_block_x)(Scratch *S, const uint8_t *in, size_t blen, const uint8_t *R, uint8_t *restrict T, size_t n)
{
    size_t i, o = 1, bp = 0, bits = 0; int c, s, j, u, q_, ncls; uint16_t used; uint32_t len, x[NL]; const uint8_t *p, *pend, *raw;
    uint8_t map[256], have[MAXOWN + 1]; uint8_t *restrict sym = S->sym; const Dec *restrict dt = S->dec;
    if (!R || blen < o + 1) return 1;
    memset(have, 0, sizeof(have));
    ncls = in[o++]; if (ncls > MAXOWN || blen < o + (size_t)ncls + 2) return 1;
    memset(map, ncls, 256); for (j = 0; j < ncls; j++) map[in[o++]] = (uint8_t)j;
    memcpy(&used, in + o, 2); o += 2;
    for (u = 0; u < used; u++) {
        Dec *d; uint32_t fq[NS], cum = 0, tot = 0; uint8_t list[NS]; int kind, k, q; uint64_t acc = 0; unsigned nb = 0;
        if (blen < o + 3) return 1;
        c = in[o++]; kind = in[o++]; if (c > ncls || kind > 1) return 1;
        memset(fq, 0, sizeof(fq));
        if (kind == 0) { k = in[o++] + 1; if (blen < o + (size_t)k) return 1; memcpy(list, in + o, (size_t)k); o += (size_t)k; }
        else { if (blen < o + NS / 8) return 1; k = 0; for (s = 0; s < NS; s++) if ((in[o + (s >> 3)] >> (s & 7)) & 1) list[k++] = (uint8_t)s; o += NS / 8; if (!k) return 1; }
        if (blen < o + ((size_t)k * 11 + 7) / 8) return 1;
        for (j = 0; j < k; j++) { while (nb < 11) { acc |= (uint64_t)in[o++] << nb; nb += 8; } fq[list[j]] += (uint32_t)(acc & 0x7FF) + 1; acc >>= 11; nb -= 11; }
        for (s = 0; s < NS; s++) tot += fq[s];
        if (tot != TOT) return 1;
        d = &S->dec[c];
        for (s = 0; s < NS; s++) { d->fc[s] = fq[s] | (cum << 16); for (q = 0; q < (int)fq[s]; q++) d->slot[cum + (uint32_t)q] = (uint8_t)s; cum += fq[s]; }
        have[c] = 1;
    }
    for (c = 0; c <= ncls; c++) if (!have[c]) { Dec *d = &S->dec[c]; memset(d->fc, 0, sizeof(d->fc)); d->fc[0] = TOT; memset(d->slot, 0, TOT); }
    if (blen < o + 4 * NL + 4) return 1;
    memcpy(x, in + o, 4 * NL); o += 4 * NL; memcpy(&len, in + o, 4); o += 4;
    if (len > blen - o) return 1;
    p = in + o; pend = p + len; raw = pend;
#define TAB(ii) (&dt[map[EF(FN(rd)(R, ii))]])
    i = 0;
    for (;;) { size_t g = (n - i) / NL, r2 = (size_t)(pend - p) / (2 * NL), k; if (r2 < g) g = r2; if (g < 8) break; for (k = 0; k < g; k++, i += NL) for (q_ = 0; q_ < NL; q_++) x[q_] = get16(x[q_], &p, TAB(i + q_), &sym[i + q_]); }
    for (; i + NL <= n; i += NL) { for (q_ = 0; q_ < NL; q_++) x[q_] = get16(x[q_], &p, TAB(i + q_), &sym[i + q_]); if (p > pend) return 1; }
    for (; i < n; i++) { if (p > pend) return 1; x[i & (NL - 1)] = get16(x[i & (NL - 1)], &p, TAB(i), &sym[i]); }
#undef TAB
    if (p > pend) return 1;
    for (i = 0; i < n; i++) { unsigned q = ((unsigned)sym[i] & (XH - 1)) >> 2; bits += q ? q - 1 : 0; }
    if ((bits + 7) / 8 > blen - (size_t)(raw - in)) return 1;
#pragma clang loop vectorize(disable) interleave(disable)
    for (i = 0; i < n; i++) {
        uint32_t r = FN(rd)(R, i); unsigned sv = sym[i], fl = (sv >> XSH) & 1u, s2 = sv & (XH - 1), q = s2 >> 2, ln = q ? q - 1 : 0, hi = q ? (4u | (s2 & 3u)) : s2; uint64_t w, z; int64_t d;
        memcpy(&w, raw + (bp >> 3), 8); z = ((uint64_t)hi << ln) | ((w >> (bp & 7)) & (((uint64_t)1 << ln) - 1)); bp += ln;
        d = (int64_t)(z >> 1) ^ -(int64_t)(z & 1);
        FN(wr)(T, i, ((((r >> (FD_W - 1)) ^ fl) & 1u) << (FD_W - 1)) | ((uint32_t)((int64_t)(r & MAGMASK) + d) & MAGMASK));
    }
    return 0;
}
#undef XSH
#undef XH

static size_t FN(enc_block)(Scratch *S, const uint8_t *T, const uint8_t *R, size_t n, uint8_t *out)
'''
sub(d + "/fdl4_tpl.h", "\nstatic size_t FN(enc_block)(Scratch *S, const uint8_t *T, const uint8_t *R, size_t n, uint8_t *out)\n", X)
sub(d + "/fdl4_tpl.h", "    uint8_t map[256]; uint64_t cd = 0, cs = 0, rawbits = 0; int fast = FD_W == 32 && S->level != 1;\n",
    "    uint8_t map[256]; uint64_t cd = 0, cs = 0, rawbits = 0; int fast = FD_W == 32 && S->level != 1;\n    if (R && S->level == 1) { size_t xo = FN(enc_block_x)(S, T, R, n, out); if (xo) return xo; R = NULL; }\n")
sub(d + "/fdl4_tpl.h", "    mode = in[o++]; memset(have, 0, sizeof(have));\n", "    mode = in[o++]; memset(have, 0, sizeof(have));\n    if (mode == 5) return FN(dec_block_x)(S, in, blen, R, T, n);\n")
print("patched")
