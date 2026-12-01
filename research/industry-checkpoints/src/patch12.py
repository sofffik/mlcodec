"""1) decode tables of the prefix-code modes packed densely (rows 4 KB apart all landed in the same L1 cache sets and evicted each other);
   2) true Huffman code lengths (two smallest weights merged repeatedly) before the length limit, instead of the power-of-two start."""
D = "C:/tmp/industry/checkpoints/src/"
def rep(s, a, b, count=None):
    assert a in s, a[:80]
    if count is not None: assert s.count(a) == count, (s.count(a), a[:60])
    return s.replace(a, b)
m = open(D + "fdl4.c").read()
m = rep(m, "uint16_t hc[MAXOWN + 1][NS], ht[MAXOWN + 1][1 << HMAXS];", "uint16_t hc[MAXOWN + 1][NS], htd[MAXOWN + 1][1 << HMAXD], htt[MAXOWNT + 1][1 << HMAXT], ht0[1 << HMAXS];")
a = m.index("static uint64_t huff_lengths("); b = m.index("static inline uint32_t bitrev(")
m = m[:a] + '''static uint64_t huff_lengths(const uint32_t *h, int ns, int maxlen, uint8_t *len)
{
    uint64_t w[2 * NS], bits = 0; int par[2 * NS], act[NS], na = 0, nn, s, i; long K = 0, full = 1L << maxlen;
    for (s = 0; s < ns; s++) { len[s] = 0; if (h[s]) { w[s] = h[s]; act[na++] = s; } }
    if (!na) return 0;
    if (na == 1) { len[act[0]] = 1; return h[act[0]]; }
    nn = ns;
    while (na > 1) {                                        /* merge the two lightest (ties: the earlier entry) */
        int a = 0, b = 1, t;
        if (w[act[b]] < w[act[a]]) { t = a; a = b; b = t; }
        for (i = 2; i < na; i++) { if (w[act[i]] < w[act[a]]) { b = a; a = i; } else if (w[act[i]] < w[act[b]]) b = i; }
        w[nn] = w[act[a]] + w[act[b]]; par[act[a]] = nn; par[act[b]] = nn;
        if (a > b) { t = a; a = b; b = t; }
        act[a] = nn; act[b] = act[na - 1]; na--; nn++;
    }
    par[nn - 1] = -1;
    for (s = 0; s < ns; s++) if (h[s]) { int d = 0, p = s; while (par[p] >= 0) { p = par[p]; d++; } if (d > maxlen) d = maxlen; len[s] = (uint8_t)d; K += full >> d; }
    while (K > full) { int best = -1; for (s = 0; s < ns; s++) if (len[s] && len[s] < maxlen && (best < 0 || h[s] < h[best])) best = s; if (best < 0) break; K -= full >> (len[best] + 1); len[best]++; }
    for (;;) { int best = -1; for (s = 0; s < ns; s++) if (len[s] > 1 && (full >> len[s]) <= full - K && (best < 0 || h[s] > h[best])) best = s; if (best < 0) break; K += full >> len[best]; len[best]--; }
    for (s = 0; s < ns; s++) bits += (uint64_t)h[s] * len[s];
    return bits;
}
''' + m[b:]
open(D + "fdl4.c", "w").write(m)
s = open(D + "fdl4_tpl.h").read()
# fast modes
s = rep(s, "const uint16_t (*restrict ht)[1 << HMAXS] = (const uint16_t (*)[1 << HMAXS])S->ht; uint32_t l32; const uint8_t *p = in + 4 * NLF;", "const uint16_t (*restrict ht)[1 << HMAXD] = (const uint16_t (*)[1 << HMAXD])S->htd; uint32_t l32; const uint8_t *p = in + 4 * NLF;", 1)
s = rep(s, "const uint16_t *restrict h0 = S->ht[0];", "const uint16_t *restrict h0 = S->ht0;", 1)
s = rep(s, "huff_table(in + o, NSDW, HMAXD, S->ht[c]); o += NSDW;", "huff_table(in + o, NSDW, HMAXD, S->htd[c]); o += NSDW;", 1)
s = rep(s, "if (mode == 3) { huff_table(in + o, NS, HMAXS, S->ht[0]); o += NS;", "if (mode == 3) { huff_table(in + o, NS, HMAXS, S->ht0); o += NS;", 1)
# turbo
s = rep(s, "const uint16_t (*restrict ht)[1 << HMAXS] = (const uint16_t (*)[1 << HMAXS])S->ht; uint32_t l32, mask = (1u << tbits) - 1;", "const uint16_t (*restrict ht)[1 << HMAXT] = (const uint16_t (*)[1 << HMAXT])S->htt; const uint16_t *restrict h0 = S->ht0; uint32_t l32, mask = (1u << tbits) - 1;", 1)
s = rep(s, "#define TB(ii) (R ? ht[map[EF(rd16(R, ii))]] : ht[0])", "#define TB(ii) (R ? ht[map[EF(rd16(R, ii))]] : h0)", 1)
s = rep(s, "huff_table(in + o, NS, HMAXT, S->ht[c]); o += NS;", "huff_table(in + o, NS, HMAXT, S->htt[c]); o += NS;", 1)
s = rep(s, "memset(map, 0, 256); huff_table(in + o, NS, HMAXS, S->ht[0]); o += NS;", "memset(map, 0, 256); huff_table(in + o, NS, HMAXS, S->ht0); o += NS;", 1)
open(D + "fdl4_tpl.h", "w").write(s); print("patched")
