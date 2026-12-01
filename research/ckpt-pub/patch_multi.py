"""16-bit planes decoder: up to four symbols per table lookup (was two); the eight-streams-in-flight experiment is removed
(servers: no gain on Neoverse-N2, slower on Xeon). Decoder only, the format does not change. usage: patch_multi.py fdl4.c fdl4_tpl.h"""
import sys
C, T = sys.argv[1], sys.argv[2]
def load(p): return open(p, newline="").read().replace("\r\n", "\n")
def cut(s, start, end, new):
    a = s.index(start); b = s.index(end, a); return s[:a] + new + s[b:]
def rep(s, a, b):
    assert s.count(a) == 1, (s.count(a), a[:90]); return s.replace(a, b)
DEC = r'''/* Unchecked rounds for four streams. A round is five lookups per stream and takes at most 55 bits. With the multi-symbol
   table (t4: symbols in bytes 0..3, bits in byte 4, symbol count in byte 5) it gives at most 20 symbols and each lookup
   writes four bytes; with the one-symbol table (t1: symbol | bits << 8) it gives exactly 5. It stops when some stream is
   within two rounds of its end; the caller finishes each stream. */
static void pl_rounds4(const uint64_t *restrict t4, const uint16_t *restrict t1, int multi, const uint8_t **lp, const size_t *lim, size_t *bp, uint8_t **op, uint8_t **oe)
{
    for (;;) {
        size_t g = (size_t)-1, k; int s;
        for (s = 0; s < 4; s++) { size_t so = (size_t)(oe[s] - op[s]) / (multi ? 20 : 5), sb = bp[s] < lim[s] ? (lim[s] - bp[s]) / 55 : 0; if (so < g) g = so; if (sb < g) g = sb; }
        if (g < 2) return;
        {
            uint8_t *o0 = op[0], *o1 = op[1], *o2 = op[2], *o3 = op[3]; size_t b0 = bp[0], b1 = bp[1], b2 = bp[2], b3 = bp[3];
            const uint8_t *q0 = lp[0], *q1 = lp[1], *q2 = lp[2], *q3 = lp[3];
            for (k = 0; k < g; k++) {
                uint64_t w0, w1, w2, w3; unsigned u0 = 0, u1 = 0, u2 = 0, u3 = 0; int j;
                memcpy(&w0, q0 + (b0 >> 3), 8); w0 >>= (b0 & 7); memcpy(&w1, q1 + (b1 >> 3), 8); w1 >>= (b1 & 7);
                memcpy(&w2, q2 + (b2 >> 3), 8); w2 >>= (b2 & 7); memcpy(&w3, q3 + (b3 >> 3), 8); w3 >>= (b3 & 7);
                if (multi) {
                    uint64_t e;
                    for (j = 0; j < 5; j++) {
                        e = t4[w0 & PLM]; memcpy(o0, &e, 4); o0 += (e >> 40); w0 >>= (e >> 32) & 255; u0 += (unsigned)(e >> 32) & 255;
                        e = t4[w1 & PLM]; memcpy(o1, &e, 4); o1 += (e >> 40); w1 >>= (e >> 32) & 255; u1 += (unsigned)(e >> 32) & 255;
                        e = t4[w2 & PLM]; memcpy(o2, &e, 4); o2 += (e >> 40); w2 >>= (e >> 32) & 255; u2 += (unsigned)(e >> 32) & 255;
                        e = t4[w3 & PLM]; memcpy(o3, &e, 4); o3 += (e >> 40); w3 >>= (e >> 32) & 255; u3 += (unsigned)(e >> 32) & 255;
                    }
                } else {
                    uint32_t e;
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
    uint64_t *restrict t4 = S->t4; const uint16_t *restrict t1 = S->ht0; const uint8_t *lp[PSEG]; uint8_t *op[PSEG], *oe[PSEG], lens[NS];
    size_t bp[PSEG], lim[PSEG], at, m = (n + PSEG - 1) / PSEG; uint32_t l32, x, total = 0; unsigned na; int s, multi = 0;
    if (blen < 1) return 1;
    if (in[0] == 1) { if (blen < 2) return 1; memset(sym, in[1], n); *used_out = 2; return 0; }
    if (in[0] != 0 || blen < 2) return 1;
    na = (unsigned)in[1] + 1;
    if (blen < 2 + (size_t)na + 4 * PSEG) return 1;
    memset(lens, 0, NS); memcpy(lens, in + 2, na);
    huff_table(lens, NS, HMAXS, S->ht0);
    if (n >= 32768) {                                                      /* the big table pays for itself only on a big block */
        for (x = 0; x <= PLM; x++) {
            uint64_t e = 0; unsigned bits = 0, cnt = 0;
            while (cnt < 4) {                                              /* a further code counts only if it lies wholly inside the index */
                uint32_t e1 = t1[x >> bits], l1 = e1 >> 8;
                if (!l1) { if (!cnt) { e = e1 & 255; cnt = 1; } break; }  /* no code here (damaged table): one symbol, no bits */
                if (bits + l1 > HMAXS) break;
                e |= (uint64_t)(e1 & 255) << (8 * cnt); bits += l1; cnt++;
            }
            t4[x] = e | (uint64_t)bits << 32 | (uint64_t)cnt << 40; total += cnt;
        }
        multi = total * 2 >= 3 * (PLM + 1);                                /* at least 1.5 symbols per lookup on average */
    }
    at = 2 + (size_t)na + 4 * PSEG;
    for (s = 0; s < PSEG; s++) {
        size_t a = (size_t)s * m, b; if (a > n) a = n;
        b = a + m > n ? n : a + m;
        memcpy(&l32, in + 2 + na + 4 * s, 4); if (l32 > blen - at) return 1;
        lp[s] = in + at; at += l32; lim[s] = (size_t)l32 * 8; bp[s] = 0; op[s] = sym + a; oe[s] = sym + b;
    }
    pl_rounds4(t4, t1, multi, lp, lim, bp, op, oe);
    pl_rounds4(t4, t1, multi, lp + 4, lim + 4, bp + 4, op + 4, oe + 4);
    /* what is left of each stream: checked. Rounds of five multi-symbol lookups while they fit, then one symbol at a time. */
    for (s = 0; s < PSEG; s++) {
        uint8_t *p = op[s]; size_t b = bp[s]; const uint8_t *q = lp[s];
        while (multi && (size_t)(oe[s] - p) >= 20 && b <= lim[s] && lim[s] - b >= 55) {
            uint64_t w, e; int j; unsigned u = 0;
            memcpy(&w, q + (b >> 3), 8); w >>= (b & 7);
            for (j = 0; j < 5; j++) { e = t4[w & PLM]; memcpy(p, &e, 4); p += (e >> 40); w >>= (e >> 32) & 255; u += (unsigned)(e >> 32) & 255; }
            b += u;
        }
        while (p < oe[s]) { uint64_t w; uint32_t e; if (b > lim[s]) return 1; memcpy(&w, q + (b >> 3), 8); w >>= (b & 7); e = t1[w & PLM]; *p++ = (uint8_t)e; b += e >> 8; }
        if (b > lim[s]) return 1;
    }
    *used_out = at; return 0;
}
'''
t = load(T)
t = cut(t, "/* Unchecked rounds for four streams. A round is five lookups per stream: at most 55 bits,", "/* one block in the planes layout; 0 = not used for this block", DEC)
assert "PL8" not in t and "pl_rounds8" not in t and "t2[" not in t
open(T, "w", newline="\n").write(t)
m = load(C)
m = rep(m, "#ifndef PL8\n#define PL8 0                /* 16-bit planes decoder: 1 = eight code streams in flight, 0 = two groups of four */\n#endif\n", "")
m = rep(m, "Dec dec[NC]; uint32_t mt[TOT];", "Dec dec[NC]; uint32_t mt[TOT]; uint64_t t4[1 << HMAXS];")
open(C, "w", newline="\n").write(m); print("multi-symbol decoder in place")
