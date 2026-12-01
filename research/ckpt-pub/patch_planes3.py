"""16-bit planes, second version. usage: patch_planes3.py fdl4.c fdl4_tpl.h
Size: quotients >= 64 go to a 17-bit side list (the long tail of rare symbols was what the 11-bit code limit paid for), and
every class is fitted to the shared table on a sample. Speed: compact sample, chunked delta passes (32-bit scratch stays in
the first-level cache), raw plane written straight into the output, eight code streams, single-symbol decode loop when
two-symbol lookups would be rare, block written straight into the output when one thread codes the tensor."""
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
 *   mode 7 (SINGLE): raw plane (n bytes: the low 7 bits and the sign of each value), then the codes of bits 7..14.
 *   mode 8 (DELTA):  z = zigzag(ord(t) - ord(r)); k = kt[class of r], class = bits 7..14 of r; coded byte = min(z >> k, PESC);
 *                    layout: kt[256], side count, raw length, raw plane (the low k bits of every z, packed), side list
 *                    (the whole z, 17 bits, of every value whose coded byte is PESC), then the codes.
 * The coded bytes are cut into PSEG runs of equal length, each with its own bit stream. The decoder handles four streams
 * at a time, writes each run front to back, and takes two symbols per table lookup when the codes are short enough. */
#define PSEG 8
#define PLM ((1u << HMAXS) - 1)
#define PESC 64
#define PCH 4096                /* DELTA works in chunks of this many values: its 32-bit scratch stays in the first-level cache */
static inline int32_t pl_ord(uint32_t u) { return (int32_t)(int16_t)(uint16_t)(u ^ ((0u - (u >> 15)) & 0x7FFFu)); }
static inline uint32_t pl_unord(uint32_t v) { v &= 0xFFFFu; return v ^ ((0u - (v >> 15)) & 0x7FFFu); }

/* codes of n symbols: PSEG stream lengths (u32), then the streams. Four codes go into the bit buffer per store. */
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
/* Unchecked rounds for four streams. A round is five lookups per stream: at most 55 bits, and at most 10 symbols with the
   two-symbol table (t2: symbol 1 | symbol 2 << 8 | bits << 16 | symbols << 24) or exactly 5 with the one-symbol table
   (t1: symbol | bits << 8). It stops when some stream is within two rounds of its end; the caller finishes each stream. */
static void pl_rounds4(const uint32_t *restrict t2, const uint16_t *restrict t1, int dbl, const uint8_t **lp, const size_t *lim, size_t *bp, uint8_t **op, uint8_t **oe)
{
    for (;;) {
        size_t g = (size_t)-1, k; int s;
        for (s = 0; s < 4; s++) { size_t so = (size_t)(oe[s] - op[s]) / (dbl ? 10 : 5), sb = bp[s] < lim[s] ? (lim[s] - bp[s]) / 55 : 0; if (so < g) g = so; if (sb < g) g = sb; }
        if (g < 2) return;
        {
            uint8_t *o0 = op[0], *o1 = op[1], *o2 = op[2], *o3 = op[3]; size_t b0 = bp[0], b1 = bp[1], b2 = bp[2], b3 = bp[3];
            const uint8_t *q0 = lp[0], *q1 = lp[1], *q2 = lp[2], *q3 = lp[3];
            for (k = 0; k < g; k++) {
                uint64_t w0, w1, w2, w3; uint32_t e; unsigned u0 = 0, u1 = 0, u2 = 0, u3 = 0; int j;
                memcpy(&w0, q0 + (b0 >> 3), 8); w0 >>= (b0 & 7); memcpy(&w1, q1 + (b1 >> 3), 8); w1 >>= (b1 & 7);
                memcpy(&w2, q2 + (b2 >> 3), 8); w2 >>= (b2 & 7); memcpy(&w3, q3 + (b3 >> 3), 8); w3 >>= (b3 & 7);
                if (dbl) {
                    for (j = 0; j < 5; j++) {
                        e = t2[w0 & PLM]; memcpy(o0, &e, 2); o0 += e >> 24; w0 >>= (e >> 16) & 255; u0 += (e >> 16) & 255;
                        e = t2[w1 & PLM]; memcpy(o1, &e, 2); o1 += e >> 24; w1 >>= (e >> 16) & 255; u1 += (e >> 16) & 255;
                        e = t2[w2 & PLM]; memcpy(o2, &e, 2); o2 += e >> 24; w2 >>= (e >> 16) & 255; u2 += (e >> 16) & 255;
                        e = t2[w3 & PLM]; memcpy(o3, &e, 2); o3 += e >> 24; w3 >>= (e >> 16) & 255; u3 += (e >> 16) & 255;
                    }
                } else {
                    for (j = 0; j < 5; j++) {
                        e = t1[w0 & PLM]; o0[j] = (uint8_t)e; w0 >>= e >> 8; u0 += e >> 8;
                        e = t1[w1 & PLM]; o1[j] = (uint8_t)e; w1 >>= e >> 8; u1 += e >> 8;
                        e = t1[w2 & PLM]; o2[j] = (uint8_t)e; w2 >>= e >> 8; u2 += e >> 8;
                        e = t1[w3 & PLM]; o3[j] = (uint8_t)e; w3 >>= e >> 8; u3 += e >> 8;
                    }
                    o0 += 5; o1 += 5; o2 += 5; o3 += 5;
                }
                b0 += u0; b1 += u1; b2 += u2; b3 += u3;
            }
            op[0] = o0; op[1] = o1; op[2] = o2; op[3] = o3; bp[0] = b0; bp[1] = b1; bp[2] = b2; bp[3] = b3;
        }
    }
}
/* Reads the codes section into sym[0..n). First byte: 1 = every symbol is the next byte; 0 = count of code lengths - 1,
   the lengths, PSEG stream sizes, the streams. *used_out = bytes consumed. Non-zero on a bad section. */
static int pl_get_codes(Scratch *S, const uint8_t *in, size_t blen, size_t *used_out, uint8_t *restrict sym, size_t n)
{
    uint32_t *restrict t2 = S->mt; const uint16_t *restrict t1 = S->ht0; const uint8_t *lp[PSEG]; uint8_t *op[PSEG], *oe[PSEG], lens[NS];
    size_t bp[PSEG], lim[PSEG], at, m = (n + PSEG - 1) / PSEG; uint32_t l32, x, nd = 0; unsigned na; int s, dbl;
    if (blen < 1) return 1;
    if (in[0] == 1) { if (blen < 2) return 1; memset(sym, in[1], n); *used_out = 2; return 0; }
    if (in[0] != 0 || blen < 2) return 1;
    na = (unsigned)in[1] + 1;
    if (blen < 2 + (size_t)na + 4 * PSEG) return 1;
    memset(lens, 0, NS); memcpy(lens, in + 2, na);
    huff_table(lens, NS, HMAXS, S->ht0);
    for (x = 0; x <= PLM; x++) {
        uint32_t e1 = t1[x], l1 = e1 >> 8, e2, l2;
        if (!l1) { t2[x] = (e1 & 255) | 1u << 24; continue; }            /* no code here (damaged table): one symbol, no bits */
        e2 = t1[x >> l1]; l2 = e2 >> 8;                                    /* a second code counts only if it lies wholly inside the index */
        if (l2 && l1 + l2 <= HMAXS) { t2[x] = (e1 & 255) | (e2 & 255) << 8 | (l1 + l2) << 16 | 2u << 24; nd++; }
        else t2[x] = (e1 & 255) | l1 << 16 | 1u << 24;
    }
    dbl = nd * 2 >= PLM + 1;                                               /* two symbols on at least half of the lookups: worth the dearer step */
    at = 2 + (size_t)na + 4 * PSEG;
    for (s = 0; s < PSEG; s++) {
        size_t a = (size_t)s * m, b; if (a > n) a = n;
        b = a + m > n ? n : a + m;
        memcpy(&l32, in + 2 + na + 4 * s, 4); if (l32 > blen - at) return 1;
        lp[s] = in + at; at += l32; lim[s] = (size_t)l32 * 8; bp[s] = 0; op[s] = sym + a; oe[s] = sym + b;
    }
    pl_rounds4(t2, t1, dbl, lp, lim, bp, op, oe);
    pl_rounds4(t2, t1, dbl, lp + 4, lim + 4, bp + 4, op + 4, oe + 4);
    /* what is left of each stream: checked. Rounds of five two-symbol lookups while they fit, then one symbol at a time. */
    for (s = 0; s < PSEG; s++) {
        uint8_t *p = op[s]; size_t b = bp[s]; const uint8_t *q = lp[s];
        while ((size_t)(oe[s] - p) >= 10 && b <= lim[s] && lim[s] - b >= 55) {
            uint64_t w; uint32_t e; int j; unsigned u = 0;
            memcpy(&w, q + (b >> 3), 8); w >>= (b & 7);
            for (j = 0; j < 5; j++) { e = t2[w & PLM]; memcpy(p, &e, 2); p += e >> 24; w >>= (e >> 16) & 255; u += (e >> 16) & 255; }
            b += u;
        }
        while (p < oe[s]) { uint64_t w; uint32_t e; if (b > lim[s]) return 1; memcpy(&w, q + (b >> 3), 8); w >>= (b & 7); e = t1[w & PLM]; *p++ = (uint8_t)e; b += e >> 8; }
        if (b > lim[s]) return 1;
    }
    *used_out = at; return 0;
}
/* one block in the planes layout; 0 = not used for this block (the compact coder takes it) */
static size_t enc_planes16(Scratch *S, const uint8_t *T, const uint8_t *R, size_t n, uint8_t *out)
{
    uint8_t *restrict sym = S->sym; uint32_t (*restrict hs)[64][NS] = S->hs; uint32_t h[NS]; uint8_t lens[NS], kt[256];
    size_t i, o = 0, ne = 0; int delta = 0, c, used = 0, na = 1;
    if (R) {
        /* a sample, copied out so that the passes below run on a few kilobytes: choose k per class, and DELTA or SINGLE */
        uint32_t *restrict zs = (uint32_t *)S->lane[1], sumL[256], cnt[256], gs = 0, gk; uint8_t *restrict es = S->lane[2], *restrict xs = S->lane[3];
        size_t step = n / 1024, m = 0, j; uint64_t cd, ce, cs, rawbits = 0, nesc = 0; int it;
        step = step < 1 ? 1 : step > 32 ? 32 : step;
        for (i = 0; i < n; i += step, m++) {
            uint32_t t = rd16(T, i), r = rd16(R, i); int32_t d = pl_ord(t) - pl_ord(r);
            zs[m] = ((uint32_t)d << 1) ^ (uint32_t)(d >> 31); es[m] = (uint8_t)(r >> 7); xs[m] = (uint8_t)(t >> 7);
        }
        memset(sumL, 0, sizeof(sumL)); memset(cnt, 0, sizeof(cnt));
        for (j = 0; j < m; j++) { uint32_t z = zs[j]; unsigned L = (unsigned)(32 - __builtin_clz(z | 1)) - (unsigned)(z == 0); sumL[es[j]] += L; cnt[es[j]]++; gs += L; }
        gk = (2 * gs + (uint32_t)m) / (2 * (uint32_t)m); gk = gk > 1 ? gk - 1 : 0; gk = gk > 16 ? 16 : gk;
        for (c = 0; c < 256; c++) {                                             /* start: mean bit length of z in the class, minus one */
            uint32_t k = gk;
            if (cnt[c] >= 8) { k = (2 * sumL[c] + cnt[c]) / (2 * cnt[c]); k = k > 1 ? k - 1 : 0; }
            kt[c] = (uint8_t)(k > 16 ? 16 : k);
        }
        for (it = 0; it < 2; it++) {                                            /* fit: each class moves k by -1 / 0 / +1 to what is cheapest under the shared table */
            uint32_t cost[3][256]; uint8_t ln[PESC + 1];
            memset(h, 0, sizeof(h));
            for (j = 0; j < m; j++) { uint32_t q = zs[j] >> kt[es[j]]; h[q > PESC ? PESC : q]++; }
            huff_lengths(h, PESC + 1, HMAXS, lens);
            for (c = 0; c <= PESC; c++) ln[c] = (uint8_t)(lens[c] ? lens[c] : HMAXS + 1);
            memset(cost, 0, sizeof(cost));
            for (j = 0; j < m; j++) {
                unsigned e = es[j]; uint32_t z = zs[j]; int k0 = kt[e], dl;
                for (dl = 0; dl < 3; dl++) { int kc = k0 + dl - 1; uint32_t q; kc = kc < 0 ? 0 : kc > 16 ? 16 : kc; q = z >> kc; q = q > PESC ? PESC : q; cost[dl][e] += (uint32_t)kc + ln[q] + (q == PESC ? 17u : 0u); }
            }
            for (c = 0; c < 256; c++) if (cnt[c] >= 4) {
                int b = 1, kc; if (cost[0][c] < cost[b][c]) b = 0;
                if (cost[2][c] < cost[b][c]) b = 2;
                kc = (int)kt[c] + b - 1; kt[c] = (uint8_t)(kc < 0 ? 0 : kc > 16 ? 16 : kc);
            }
        }
        memset(h, 0, sizeof(h));
        for (j = 0; j < m; j++) { unsigned k = kt[es[j]]; uint32_t q = zs[j] >> k; q = q > PESC ? PESC : q; h[q]++; rawbits += k; nesc += q == PESC; }
        cd = huff_lengths(h, PESC + 1, HMAXS, lens) + rawbits + 17 * nesc; ce = (cost_row(h, PESC + 1) >> 16) + rawbits + 17 * nesc;
        memset(h, 0, sizeof(h));
        for (j = 0; j < m; j++) h[xs[j]]++;
        cs = huff_lengths(h, NS, HMAXS, lens) + 8 * (uint64_t)m;
        if (cd <= cs) {
            if (cd * 100 > ce * 103 + m) return 0;                              /* prefix codes waste too much on this block */
            delta = 1;
        }
    }
    for (c = 0; c < 4; c++) memset(hs[c][0], 0, sizeof(hs[c][0]));
    if (delta) {
        uint32_t km[256], zc[PCH], ne32, rl; uint8_t cc[PCH]; uint8_t *restrict rawd = out + 265, *restrict side = (uint8_t *)S->words;
        size_t emax = n / 64 + 16, pos = 0, spos = 0, i0; uint64_t acc = 0, sacc = 0; unsigned nb = 0, snb = 0;
        for (c = 0; c < 256; c++) km[c] = ((1u << kt[c]) - 1) << 8 | kt[c];     /* mask of k bits << 8 | k */
        for (i0 = 0; i0 < n; i0 += PCH) {
            size_t mm = n - i0 < PCH ? n - i0 : PCH, j; const uint8_t *restrict Tc = T + 2 * i0, *restrict Rc = R + 2 * i0; uint8_t *restrict sy = sym + i0;
            for (j = 0; j < mm; j++) { uint32_t t = rd16(Tc, j), r = rd16(Rc, j); int32_t d = pl_ord(t) - pl_ord(r); zc[j] = ((uint32_t)d << 1) ^ (uint32_t)(d >> 31); cc[j] = (uint8_t)(r >> 7); }    /* vectorisable */
/* one value: its coded byte; its whole z to the side list if the byte is PESC; its low k bits to the bit buffer (three values per store) */
#define PL_STEP(J) do { uint32_t z = zc[J], v = km[cc[J]], q = z >> (v & 255); q = q > PESC ? PESC : q; sy[J] = (uint8_t)q; hs[(J) & 3][0][q]++; \
                if (q == PESC) { if (ne == emax) return 0; sacc |= (uint64_t)z << snb; snb += 17; memcpy(side + spos, &sacc, 8); spos += snb >> 3; sacc >>= (snb & 56); snb &= 7; ne++; } \
                acc |= (uint64_t)(z & (v >> 8)) << nb; nb += v & 255; } while (0)
            for (j = 0; j + 3 <= mm; j += 3) { PL_STEP(j); PL_STEP(j + 1); PL_STEP(j + 2); memcpy(rawd + pos, &acc, 8); pos += nb >> 3; acc >>= (nb & 56); nb &= 7; }
            for (; j < mm; j++) { PL_STEP(j); memcpy(rawd + pos, &acc, 8); pos += nb >> 3; acc >>= (nb & 56); nb &= 7; }
#undef PL_STEP
        }
        if (nb) { memcpy(rawd + pos, &acc, 8); pos++; }
        if (snb) { memcpy(side + spos, &sacc, 8); spos++; }
        out[0] = 8; memcpy(out + 1, kt, 256); ne32 = (uint32_t)ne; memcpy(out + 257, &ne32, 4); rl = (uint32_t)pos; memcpy(out + 261, &rl, 4);
        o = 265 + pos; memcpy(out + o, side, spos); o += spos;
    } else {
        uint8_t *restrict rawd = out + 1; uint32_t *restrict h0 = hs[0][0], *restrict h1 = hs[1][0], *restrict h2 = hs[2][0], *restrict h3 = hs[3][0];
        for (i = 0; i < n; i++) { uint32_t t = rd16(T, i); sym[i] = (uint8_t)(t >> 7); rawd[i] = (uint8_t)((t << 1) | (t >> 15)); }           /* vectorisable */
        for (i = 0; i + 4 <= n; i += 4) { h0[sym[i]]++; h1[sym[i + 1]]++; h2[sym[i + 2]]++; h3[sym[i + 3]]++; }
        for (; i < n; i++) h0[sym[i]]++;
        out[0] = 7; o = 1 + n;
    }
    for (c = 0; c < NS; c++) { h[c] = hs[0][0][c] + hs[1][0][c] + hs[2][0][c] + hs[3][0][c]; if (h[c]) { used++; na = c + 1; } }
    if (used > 1) {
        uint64_t hb = huff_lengths(h, NS, HMAXS, lens), rb = cost_row(h, NS) >> 16;
        if (!delta && hb * 100 > rb * 103 + n) return 0;                        /* same rule for SINGLE, on the whole block */
        huff_codes(lens, NS, S->hc[0]); out[o++] = 0; out[o++] = (uint8_t)(na - 1); memcpy(out + o, lens, (size_t)na); o += (size_t)na; o += pl_put_codes(sym, n, S->hc[0], out + o);
    } else { out[o++] = 1; out[o++] = sym[0]; }
    memset(out + o, 0, 8);
    return o;
}
static int dec_planes16(Scratch *S, const uint8_t *in, size_t blen, const uint8_t *R, uint8_t *restrict T, size_t n, int mode)
{
    size_t i, o, used; uint8_t *restrict sym = S->sym;
    if (mode == 7) {
        const uint8_t *restrict raw = in;
        if (blen < n || pl_get_codes(S, in + n, blen - n, &used, sym, n)) return 1;
        for (i = 0; i < n; i++) { uint32_t b = raw[i]; wr16(T, i, ((b & 1u) << 15) | ((uint32_t)sym[i] << 7) | (b >> 1)); }                /* vectorisable */
        return 0;
    }
    {
        uint32_t km[256], zc[PCH], ne, rl, left; const uint8_t *kt, *raw, *side; size_t pos = 0, spos = 0, lim, i0; uint64_t sl; int c;
        if (!R || blen < 264) return 1;
        kt = in;
        for (c = 0; c < 256; c++) { if (kt[c] > 16) return 1; km[c] = ((1u << kt[c]) - 1) << 8 | kt[c]; }
        memcpy(&ne, in + 256, 4); memcpy(&rl, in + 260, 4); o = 264;
        if (rl > blen - o) return 1;
        raw = in + o; o += rl; lim = (size_t)rl * 8;
        sl = ((uint64_t)ne * 17 + 7) / 8; if (sl > blen - o) return 1;
        side = in + o; o += (size_t)sl; left = ne;
        if (pl_get_codes(S, in + o, blen - o, &used, sym, n)) return 1;
        for (i0 = 0; i0 < n; i0 += PCH) {
            size_t mm = n - i0 < PCH ? n - i0 : PCH, j; const uint8_t *restrict Rc = R + 2 * i0, *restrict sy = sym + i0; uint8_t *restrict Tc = T + 2 * i0;
            /* raw bits: k depends on the reference only, so the bit position does not wait for the code streams. A value takes
               at most 16 bits: unchecked stretches while that many are left, one checked value otherwise. */
            for (j = 0; j < mm;) {
                size_t g = (lim - pos) / 16, end;
                if (g > mm - j) g = mm - j;
                if (!g) { uint32_t v = km[(rd16(Rc, j) >> 7) & 255], mk = v >> 8, w; if (pos + (v & 255) > lim) return 1; memcpy(&w, raw + (pos >> 3), 4); zc[j] = (uint32_t)sy[j] * (mk + 1) + ((w >> (pos & 7)) & mk); pos += v & 255; j++; continue; }
                for (end = j + g; j < end; j++) { uint32_t v = km[(rd16(Rc, j) >> 7) & 255], mk = v >> 8, w; memcpy(&w, raw + (pos >> 3), 4); zc[j] = (uint32_t)sy[j] * (mk + 1) + ((w >> (pos & 7)) & mk); pos += v & 255; }
            }
            if (left) { const uint8_t *p = sy, *pe = sy + mm; while (left && (p = (const uint8_t *)memchr(p, PESC, (size_t)(pe - p))) != NULL) { uint32_t w; memcpy(&w, side + (spos >> 3), 4); zc[p - sy] = (w >> (spos & 7)) & 0x1FFFFu; spos += 17; left--; p++; } }
            for (j = 0; j < mm; j++) { uint32_t z = zc[j], r = rd16(Rc, j), d = (z >> 1) ^ (0u - (z & 1)); wr16(Tc, j, pl_unord((uint32_t)pl_ord(r) + d)); }    /* vectorisable */
        }
        return 0;
    }
}
#endif

'''
t = load(T)
t = cut(t, "#if FD_W == 16\n/* ---- 16-bit planes (levels 0 and 2) ----", "static size_t FN(enc_block)(", PLANES)
open(T, "w", newline="\n").write(t)

m = load(C)
m = rep(m, "volatile long next; long commit; int idx;", "volatile long next; long commit; int idx, solo;                /* solo: one thread codes this tensor */")
m = rep(m, '''            size_t len = enc_job(C, S, off, n, buf); long long at; uint64_t a64, h64 = hash64(C->tg + off * wb, n * wb); uint32_t l32 = (uint32_t)len;
''', '''            size_t len; long long at; uint64_t a64, h64 = hash64(C->tg + off * wb, n * wb); uint32_t l32;
            if (C->solo && C->cap - (size_t)C->pos >= bb + 16) {                /* blocks come one after another: code straight into the output */
                at = C->pos; len = enc_job(C, S, off, n, C->out + at); a64 = (uint64_t)at; l32 = (uint32_t)len; C->pos = at + (long long)len; C->commit = (long)j + 1;
                memcpy(C->index + j * IDX1, &a64, 8); memcpy(C->index + j * IDX1 + 8, &l32, 4); memcpy(C->index + j * IDX1 + 12, &h64, 8);
                continue;
            }
            len = enc_job(C, S, off, n, buf); l32 = (uint32_t)len;
''')
m = rep(m, "    C.out = o; C.cap = cap; C.index = o + HDR; C.idx = IDX1; C.pos = (long long)(HDR + C.nblocks * IDX1);\n    run(&C, nthreads(threads, C.nblocks));",
           "    C.out = o; C.cap = cap; C.index = o + HDR; C.idx = IDX1; C.pos = (long long)(HDR + C.nblocks * IDX1);\n    C.solo = nthreads(threads, C.nblocks) <= 1;\n    run(&C, nthreads(threads, C.nblocks));")
open(C, "w", newline="\n").write(m); print("planes v2 in place")
