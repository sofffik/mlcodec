"""16-bit 'planes' layout for levels 0 and 2 (replaces the interleaved fast modes 2/3 and the turbo modes 4/5 for 16-bit values).
One prefix table codes one byte per value in four contiguous runs (the decoder takes up to two symbols per lookup);
everything else is a raw plane. usage: patch_planes.py fdl4.c fdl4_tpl.h"""
import sys
C, T = sys.argv[1], sys.argv[2]
def load(p): return open(p, newline="").read().replace("\r\n", "\n")
def cut(s, start, end, new):
    a = s.index(start); b = s.index(end, a); return s[:a] + new + s[b:]
def rep(s, a, b):
    assert s.count(a) == 1, (s.count(a), a[:90]); return s.replace(a, b)

PLANES = r'''#if FD_W == 16
/* ---- 16-bit planes (levels 0 and 2) ----
 * One prefix table (codes of at most HMAXS bits) codes one byte per value; everything else is raw.
 *   mode 7 (SINGLE): coded byte = bits 7..14 of the value (the exponent field); raw byte = the low 7 bits and the sign.
 *   mode 8 (DELTA):  z = zigzag(ord(t) - ord(r)); k = kt[class of r], class = bits 7..14 of r; coded byte = min(z >> k, 255);
 *                    raw = the low k bits of z, packed; a value with z >> k >= 255 keeps its whole z in a side list.
 * The coded bytes are cut into PSEG runs of equal length, each with its own bit stream, so the decoder has PSEG streams in
 * flight, writes each run front to back and takes up to two symbols per table lookup. */
#define PSEG 4
static inline int32_t pl_ord(uint32_t u) { return (int32_t)(int16_t)(uint16_t)(u ^ ((0u - (u >> 15)) & 0x7FFFu)); }
static inline uint32_t pl_unord(uint32_t v) { v &= 0xFFFFu; return v ^ ((0u - (v >> 15)) & 0x7FFFu); }

/* codes of n symbols: PSEG stream lengths (u32), then the streams. Four codes go into the bit buffer per write. */
static size_t pl_put_codes(const uint8_t *restrict sym, size_t n, const uint16_t *restrict hc, uint8_t *restrict out)
{
    size_t m = (n + PSEG - 1) / PSEG, o = 4 * PSEG; int s;
    for (s = 0; s < PSEG; s++) {
        size_t a = (size_t)s * m, b, i, pos = 0; uint64_t acc = 0; unsigned nb = 0, c; uint8_t *restrict dst = out + o; uint32_t l32;
        if (a > n) a = n;
        b = a + m > n ? n : a + m;
        for (i = a; i + 4 <= b; i += 4) {
            c = hc[sym[i]];     acc |= (uint64_t)(c & 0xFFF) << nb; nb += c >> 12;
            c = hc[sym[i + 1]]; acc |= (uint64_t)(c & 0xFFF) << nb; nb += c >> 12;
            c = hc[sym[i + 2]]; acc |= (uint64_t)(c & 0xFFF) << nb; nb += c >> 12;
            c = hc[sym[i + 3]]; acc |= (uint64_t)(c & 0xFFF) << nb; nb += c >> 12;
            memcpy(dst + pos, &acc, 8); pos += nb >> 3; acc >>= (nb & 56); nb &= 7;
        }
        for (; i < b; i++) { c = hc[sym[i]]; acc |= (uint64_t)(c & 0xFFF) << nb; nb += c >> 12; memcpy(dst + pos, &acc, 8); pos += nb >> 3; acc >>= (nb & 56); nb &= 7; }
        if (nb) { memcpy(dst + pos, &acc, 8); pos++; }
        l32 = (uint32_t)pos; memcpy(out + 4 * s, &l32, 4); o += pos;
    }
    return o;
}
/* Reads the codes section into sym[0..n). First byte: 1 = every symbol is the next byte; 0 = NS code lengths, then the streams.
   *used_out = bytes consumed. Non-zero on a bad section. Lookup table entry: symbol 1 | symbol 2 << 8 | bits << 16 | symbols << 24. */
static int pl_get_codes(Scratch *S, const uint8_t *in, size_t blen, size_t *used_out, uint8_t *restrict sym, size_t n)
{
    uint32_t *restrict t2 = S->mt; const uint16_t *restrict t1 = S->ht0; const uint8_t *lp[PSEG]; uint8_t *op[PSEG], *oe[PSEG]; size_t bp[PSEG], lim[PSEG], at, m = (n + PSEG - 1) / PSEG; uint32_t l32, x; int s;
    if (blen < 1) return 1;
    if (in[0] == 1) { if (blen < 2) return 1; memset(sym, in[1], n); *used_out = 2; return 0; }
    if (in[0] != 0 || blen < 1 + NS + 4 * PSEG) return 1;
    huff_table(in + 1, NS, HMAXS, S->ht0);
    for (x = 0; x < (1u << HMAXS); x++) {
        uint32_t e1 = t1[x], l1 = e1 >> 8, e2, l2;
        if (!l1) { t2[x] = (e1 & 255) | 1u << 24; continue; }            /* no code here (damaged table): one symbol, no bits */
        e2 = t1[x >> l1]; l2 = e2 >> 8;                                    /* a second code counts only if it lies wholly inside the index */
        t2[x] = (l2 && l1 + l2 <= HMAXS) ? ((e1 & 255) | (e2 & 255) << 8 | (l1 + l2) << 16 | 2u << 24) : ((e1 & 255) | l1 << 16 | 1u << 24);
    }
    at = 1 + NS + 4 * PSEG;
    for (s = 0; s < PSEG; s++) {
        size_t a = (size_t)s * m, b; if (a > n) a = n;
        b = a + m > n ? n : a + m;
        memcpy(&l32, in + 1 + NS + 4 * s, 4); if (l32 > blen - at) return 1;
        lp[s] = in + at; at += l32; lim[s] = (size_t)l32 * 8; bp[s] = 0; op[s] = sym + a; oe[s] = sym + b;
    }
    /* unchecked rounds: five lookups per stream per round take at most 55 bits and give at most 10 symbols; the two-byte write
       of the last lookup then still ends inside the stream's own run */
    for (;;) {
        size_t g = (size_t)-1, k;
        for (s = 0; s < PSEG; s++) { size_t so = (size_t)(oe[s] - op[s]) / 10, sb = bp[s] < lim[s] ? (lim[s] - bp[s]) / 55 : 0; if (so < g) g = so; if (sb < g) g = sb; }
        if (g < 2) break;
        {
            uint8_t *o0 = op[0], *o1 = op[1], *o2 = op[2], *o3 = op[3]; size_t b0 = bp[0], b1 = bp[1], b2 = bp[2], b3 = bp[3];
            const uint8_t *q0 = lp[0], *q1 = lp[1], *q2 = lp[2], *q3 = lp[3];
            for (k = 0; k < g; k++) {
                uint64_t w0, w1, w2, w3; uint32_t e; unsigned u0 = 0, u1 = 0, u2 = 0, u3 = 0; int j;
                memcpy(&w0, q0 + (b0 >> 3), 8); w0 >>= (b0 & 7); memcpy(&w1, q1 + (b1 >> 3), 8); w1 >>= (b1 & 7);
                memcpy(&w2, q2 + (b2 >> 3), 8); w2 >>= (b2 & 7); memcpy(&w3, q3 + (b3 >> 3), 8); w3 >>= (b3 & 7);
                for (j = 0; j < 5; j++) {
                    e = t2[w0 & ((1u << HMAXS) - 1)]; memcpy(o0, &e, 2); o0 += e >> 24; w0 >>= (e >> 16) & 255; u0 += (e >> 16) & 255;
                    e = t2[w1 & ((1u << HMAXS) - 1)]; memcpy(o1, &e, 2); o1 += e >> 24; w1 >>= (e >> 16) & 255; u1 += (e >> 16) & 255;
                    e = t2[w2 & ((1u << HMAXS) - 1)]; memcpy(o2, &e, 2); o2 += e >> 24; w2 >>= (e >> 16) & 255; u2 += (e >> 16) & 255;
                    e = t2[w3 & ((1u << HMAXS) - 1)]; memcpy(o3, &e, 2); o3 += e >> 24; w3 >>= (e >> 16) & 255; u3 += (e >> 16) & 255;
                }
                b0 += u0; b1 += u1; b2 += u2; b3 += u3;
            }
            op[0] = o0; op[1] = o1; op[2] = o2; op[3] = o3; bp[0] = b0; bp[1] = b1; bp[2] = b2; bp[3] = b3;
        }
    }
    /* what is left of each stream: checked. Rounds of five lookups while they fit, then one symbol at a time. */
    for (s = 0; s < PSEG; s++) {
        uint8_t *p = op[s]; size_t b = bp[s]; const uint8_t *q = lp[s];
        while ((size_t)(oe[s] - p) >= 10 && b <= lim[s] && lim[s] - b >= 55) {
            uint64_t w; uint32_t e; int j; unsigned u = 0;
            memcpy(&w, q + (b >> 3), 8); w >>= (b & 7);
            for (j = 0; j < 5; j++) { e = t2[w & ((1u << HMAXS) - 1)]; memcpy(p, &e, 2); p += e >> 24; w >>= (e >> 16) & 255; u += (e >> 16) & 255; }
            b += u;
        }
        while (p < oe[s]) { uint64_t w; uint32_t e; if (b > lim[s]) return 1; memcpy(&w, q + (b >> 3), 8); w >>= (b & 7); e = t1[w & ((1u << HMAXS) - 1)]; *p++ = (uint8_t)e; b += e >> 8; }
        if (b > lim[s]) return 1;
    }
    *used_out = at; return 0;
}
/* one block in the planes layout; 0 = not used for this block (the compact coder takes it) */
static size_t enc_planes16(Scratch *S, const uint8_t *T, const uint8_t *R, size_t n, uint8_t *out)
{
    uint8_t *restrict sym = S->sym, *restrict cx = S->cx, *restrict rawb = (uint8_t *)S->words; uint32_t *restrict z32 = (uint32_t *)S->tmp, *restrict esc = (uint32_t *)S->lane[0];
    uint32_t h[NS]; uint8_t lens[NS], kt[256]; uint32_t (*restrict hs)[64][NS] = S->hs;
    size_t i, o = 0, step = n < 4096 ? 1 : 16, ne = 0, rawlen = 0; int delta = 0, c, used = 0;
    if (R) {
        uint32_t sumL[256], cnt[256], gs = 0, gc = 0; uint8_t kc[2][256]; uint64_t cost[2], ent[2], cs; int sh, best;
        for (i = 0; i < n; i++) {                                               /* vectorisable: difference and class of every value */
            uint32_t t = rd16(T, i), r = rd16(R, i); int32_t d = pl_ord(t) - pl_ord(r);
            z32[i] = ((uint32_t)d << 1) ^ (uint32_t)(d >> 31); cx[i] = (uint8_t)(r >> 7);
        }
        /* from a sample: k per class = mean bit length of z minus 1 or 2 (the cheaper of the two), and whether DELTA beats SINGLE */
        memset(sumL, 0, sizeof(sumL)); memset(cnt, 0, sizeof(cnt));
        for (i = 0; i < n; i += step) { uint32_t z = z32[i]; unsigned L = (unsigned)(32 - __builtin_clz(z | 1)) - (unsigned)(z == 0); sumL[cx[i]] += L; cnt[cx[i]]++; }
        for (c = 0; c < 256; c++) { gs += sumL[c]; gc += cnt[c]; }
        for (sh = 0; sh < 2; sh++) {
            uint32_t gk = (2 * gs + gc) / (2 * gc), rawbits = 0, nesc = 0;
            gk = gk > (uint32_t)(sh + 1) ? gk - (uint32_t)(sh + 1) : 0;
            for (c = 0; c < 256; c++) {
                uint32_t k = gk;
                if (cnt[c] >= 8) { k = (2 * sumL[c] + cnt[c]) / (2 * cnt[c]); k = k > (uint32_t)(sh + 1) ? k - (uint32_t)(sh + 1) : 0; }
                kc[sh][c] = (uint8_t)(k > 16 ? 16 : k);
            }
            memset(h, 0, sizeof(h));
            for (i = 0; i < n; i += step) { unsigned k = kc[sh][cx[i]]; uint32_t q = z32[i] >> k; q = q > 254 ? 255 : q; h[q]++; rawbits += k; nesc += q == 255; }
            cost[sh] = huff_lengths(h, NS, HMAXS, lens) + rawbits + 32ull * nesc; ent[sh] = (cost_row(h, NS) >> 16) + rawbits + 32ull * nesc;
        }
        best = cost[1] < cost[0];
        memset(h, 0, sizeof(h));
        for (i = 0; i < n; i += step) h[(rd16(T, i) >> 7) & 255]++;
        cs = huff_lengths(h, NS, HMAXS, lens) + 8ull * gc;
        if (cost[best] <= cs) {
            if (cost[best] * 100 > ent[best] * 103 + gc) return 0;              /* prefix codes waste too much on this block */
            delta = 1; memcpy(kt, kc[best], 256);
        }
    }
    for (c = 0; c < 4; c++) memset(hs[c][0], 0, sizeof(hs[c][0]));
    if (delta) {
        size_t emax = n / 64 + 16, pos = 0; uint64_t acc = 0; unsigned nb = 0;
        for (i = 0; i < n; i++) {
            uint32_t z = z32[i]; unsigned k = kt[cx[i]]; uint32_t q = z >> k; q = q > 254 ? 255 : q;
            sym[i] = (uint8_t)q; hs[i & 3][0][q]++;
            if (q == 255) { if (ne == emax) return 0; esc[ne++] = z; }
            acc |= (uint64_t)(z & ((1u << k) - 1)) << nb; nb += k; memcpy(rawb + pos, &acc, 8); pos += nb >> 3; acc >>= (nb & 56); nb &= 7;
        }
        if (nb) { memcpy(rawb + pos, &acc, 8); pos++; }
        rawlen = pos;
    } else {
        for (i = 0; i < n; i++) { uint32_t t = rd16(T, i); sym[i] = (uint8_t)(t >> 7); rawb[i] = (uint8_t)((t << 1) | (t >> 15)); }     /* vectorisable */
        for (i = 0; i < n; i++) hs[i & 3][0][sym[i]]++;
    }
    for (c = 0; c < NS; c++) { h[c] = hs[0][0][c] + hs[1][0][c] + hs[2][0][c] + hs[3][0][c]; used += h[c] != 0; }
    if (used > 1) {
        uint64_t hb = huff_lengths(h, NS, HMAXS, lens), rb = cost_row(h, NS) >> 16;
        if (!delta && hb * 100 > rb * 103 + n) return 0;                        /* same rule for SINGLE, on the whole block */
    }
    out[o++] = delta ? 8 : 7;
    if (delta) { uint32_t ne32 = (uint32_t)ne; memcpy(out + o, kt, 256); o += 256; memcpy(out + o, &ne32, 4); o += 4; }
    if (used == 1) { out[o++] = 1; out[o++] = sym[0]; }
    else { huff_codes(lens, NS, S->hc[0]); out[o++] = 0; memcpy(out + o, lens, NS); o += NS; o += pl_put_codes(sym, n, S->hc[0], out + o); }
    if (delta) { uint32_t rl = (uint32_t)rawlen; memcpy(out + o, &rl, 4); o += 4; memcpy(out + o, rawb, rawlen); o += rawlen; memcpy(out + o, esc, 4 * ne); o += 4 * ne; }
    else { memcpy(out + o, rawb, n); o += n; }
    memset(out + o, 0, 8);
    return o;
}
static int dec_planes16(Scratch *S, const uint8_t *in, size_t blen, const uint8_t *R, uint8_t *restrict T, size_t n, int mode)
{
    size_t i, o = 0, used; uint8_t *restrict sym = S->sym;
    if (mode == 7) {
        const uint8_t *restrict raw;
        if (pl_get_codes(S, in, blen, &used, sym, n)) return 1;
        o = used; if (blen - o < n) return 1;
        raw = in + o;
        for (i = 0; i < n; i++) { uint32_t b = raw[i]; wr16(T, i, ((b & 1u) << 15) | ((uint32_t)sym[i] << 7) | (b >> 1)); }                /* vectorisable */
        return 0;
    }
    {
        uint32_t *restrict z32 = (uint32_t *)S->tmp, p2[256], mk[256], ne, rl; const uint8_t *kt, *raw, *esc; size_t pos = 0, lim; int c;
        if (!R || blen < 256 + 4) return 1;
        kt = in;
        for (c = 0; c < 256; c++) { if (kt[c] > 16) return 1; p2[c] = 1u << kt[c]; mk[c] = p2[c] - 1; }
        o = 256; memcpy(&ne, in + o, 4); o += 4;
        if (pl_get_codes(S, in + o, blen - o, &used, sym, n)) return 1;
        o += used; if (blen - o < 4) return 1;
        memcpy(&rl, in + o, 4); o += 4;
        if (rl > blen - o || (blen - o - rl) / 4 < ne) return 1;
        raw = in + o; esc = raw + rl; lim = (size_t)rl * 8;
        /* raw bits: k depends on the reference only, so the bit position does not wait for the code streams. A value takes at
           most 16 bits: unchecked stretches while that many are left, one checked value otherwise. */
        for (i = 0; i < n;) {
            size_t g = (lim - pos) / 16, end;
            if (g > n - i) g = n - i;
            if (!g) { unsigned e = (rd16(R, i) >> 7) & 255, k = kt[e]; uint32_t w; if (pos + k > lim) return 1; memcpy(&w, raw + (pos >> 3), 4); z32[i] = (uint32_t)sym[i] * p2[e] + ((w >> (pos & 7)) & mk[e]); pos += k; i++; continue; }
            for (end = i + g; i < end; i++) { unsigned e = (rd16(R, i) >> 7) & 255; uint32_t w; memcpy(&w, raw + (pos >> 3), 4); z32[i] = (uint32_t)sym[i] * p2[e] + ((w >> (pos & 7)) & mk[e]); pos += kt[e]; }
        }
        if (ne) { const uint8_t *p = sym, *pe = sym + n; uint32_t left = ne; while (left && (p = (const uint8_t *)memchr(p, 255, (size_t)(pe - p))) != NULL) { memcpy(&z32[p - sym], esc, 4); esc += 4; left--; p++; } }
        for (i = 0; i < n; i++) { uint32_t z = z32[i], r = rd16(R, i); uint32_t d = (z >> 1) ^ (0u - (z & 1)); wr16(T, i, pl_unord((uint32_t)pl_ord(r) + d)); }    /* vectorisable */
        return 0;
    }
}
#endif

'''
t = load(T)
t = cut(t, "#if FD_W == 16\n/* ---- turbo profile", "static size_t FN(enc_block)(", PLANES)
t = rep(t, "#if FD_W == 16\n    if (S->level == 2) return enc_turbo16(S, T, R, n, out);\n#endif\n", "#if FD_W == 16\n    if (S->level != 1) { size_t pl = enc_planes16(S, T, R, n, out); if (pl) return pl; }      /* 0: this block goes to the compact coder below */\n#endif\n")
t = rep(t, "int fast = S->level != 1;", "int fast = FD_W == 32 && S->level != 1;")
t = rep(t, "#if FD_W == 16\n    if (mode == 4 || mode == 5) return dec_turbo16(S, in + 1, blen - 1, R, T, n, mode);\n#endif\n", "#if FD_W == 16\n    if (mode == 7 || mode == 8) return dec_planes16(S, in + 1, blen - 1, R, T, n, mode);\n    if (mode > 1) return 1;                                 /* 16-bit blocks are compact (0, 1) or planes (7, 8) */\n#endif\n")
assert "turbo16" not in t and "read_codes" not in t and "emit_codes" not in t
open(T, "w", newline="\n").write(t)

m = load(C)
m = rep(m, "#define HMAXT 9              /* longest prefix code, turbo DELTA (512 entries per class) */\n#define MAXOWNT 15           /* classes with their own table in turbo DELTA */\n", "")
m = rep(m, "hm[MAXOWN + 1][NSD], hT[4][NC][NS], hm2[MAXOWNT + 1][NS];", "hm[MAXOWN + 1][NSD];")
m = rep(m, "htd[MAXOWN + 1][1 << HMAXD], htt[MAXOWNT + 1][1 << HMAXT], ht0[1 << HMAXS];", "htd[MAXOWN + 1][1 << HMAXD], ht0[1 << HMAXS];")
m = rep(m, "    S->cx = S->tmp = NULL; S->words = NULL;", "    S->cx = NULL; S->words = NULL;")
m = rep(m, "S->n16r = (uint16_t *)malloc((c + 8) * 2); S->wcap = c + 256;\n    ok = S->sym && S->n16t && S->n16r;", "S->n16r = (uint16_t *)malloc((c + 8) * 2); S->wcap = c + 256;\n    S->tmp = (uint8_t *)malloc(c * 5 + 256);                                    /* decoding 16-bit DELTA planes needs it too */\n    ok = S->sym && S->n16t && S->n16r && S->tmp;")
m = rep(m, "S->cx = (uint8_t *)malloc(c + 16); S->tmp = (uint8_t *)malloc(c * 5 + 256); S->words", "S->cx = (uint8_t *)malloc(c + 16); S->words")
m = rep(m, "ok = ok && S->cx && S->tmp && S->words && r->buf;", "ok = ok && S->cx && S->words && r->buf;")
m = rep(m, "/* level 0 = fast (prefix codes where they cost at most 3% more), 1 = compact (rANS everywhere),\n   2 = turbo (16-bit values: one coded byte + one raw byte per value; other data as level 0) */", "/* level 0 = fast (prefix codes where they cost at most 3% more), 1 = compact (rANS everywhere), 2 = same as 0 (kept for callers) */")
open(C, "w", newline="\n").write(m); print("planes layout in place")
