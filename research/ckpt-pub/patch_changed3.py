"""Mode 11, third pass: when very few values changed (at most 1 in 64) their positions are stored as a list of gaps
instead of a coded bitmap. A coded bitmap cannot go below one bit per bitmap byte (0.8% of a 16-bit block), which made
'one value changed' cost 16 KB per block."""
p = "C:/tmp/mlcodec-pkg/src_c/fdl4.c"; s = open(p, encoding="utf-8").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:80]); s = s.replace(a, b)

rep("/* does a sample of the block (64 values of every 1024; every value of a small block) hold at least a third of unchanged values? */",
r'''/* positions of the set bits as gaps (position minus the previous one minus one, 7 bits per byte, low bits first) */
static size_t put_gaps(const uint8_t *restrict bm, size_t n, uint8_t *restrict out)
{
    size_t nb = (n + 7) / 8, g, o = 0, prev = 0; int first = 1;
    for (g = 0; g < nb; g++) {
        unsigned m = bm[g];
        while (m) {
            unsigned j = (unsigned)__builtin_ctz(m); size_t pos = g * 8 + j, gap = first ? pos : pos - prev - 1;
            m &= m - 1; first = 0; prev = pos;
            while (gap >= 128) { out[o++] = (uint8_t)(gap | 128); gap >>= 7; }
            out[o++] = (uint8_t)gap;
        }
    }
    return o;
}
/* the inverse: exactly `ones` positions, increasing, all below n, using exactly len bytes; fills the bitmap */
static int get_gaps(const uint8_t *restrict in, size_t len, uint8_t *restrict bm, size_t n, size_t ones)
{
    size_t o = 0, k, pos = 0;
    memset(bm, 0, (n + 7) / 8);
    for (k = 0; k < ones; k++) {
        size_t gap = 0; unsigned sh = 0, b;
        do { if (o >= len || sh > 28) return 1; b = in[o++]; gap |= (size_t)(b & 127u) << sh; sh += 7; } while (b & 128u);
        if (gap >= n) return 1;
        pos = k ? pos + 1 + gap : gap;
        if (pos >= n) return 1;
        bm[pos >> 3] |= (uint8_t)(1u << (pos & 7));
    }
    return o != len;
}
/* does a sample of the block (64 values of every 1024; every value of a small block) hold at least a third of unchanged values? */''')

rep("            out[o++] = 11; memcpy(out + o, &n32, 4); o += 4; o += put_bytes(S, S->bmA, (n + 7) / 8, out + o);\n            o += enc_delta(S, C->W, S->mixA, S->mixB, n1, out + o);\n",
    "            out[o++] = 11; memcpy(out + o, &n32, 4); o += 4;\n"
    "            if (n1 * 64 <= n) { uint32_t gl = (uint32_t)put_gaps(S->bmA, n, out + o + 5); out[o] = 2; memcpy(out + o + 1, &gl, 4); o += 5 + gl; }   /* few changes: their positions */\n"
    "            else o += put_bytes(S, S->bmA, (n + 7) / 8, out + o);\n"
    "            o += enc_delta(S, C->W, S->mixA, S->mixB, n1, out + o);\n")
rep("        if (get_bitmap(S, in + o, blen - o, &used, S->bmA, n, n1)) return 1;\n        o += used; if (blen - o < 1 || in[o] == 11) return 1;\n",
    "        if (blen - o < 1) return 1;\n"
    "        if (in[o] == 2) {                                                               /* a list of positions */\n"
    "            uint32_t gl; if (blen - o < 5) return 1;\n"
    "            memcpy(&gl, in + o + 1, 4); o += 5; if (gl > blen - o || get_gaps(in + o, gl, S->bmA, n, n1)) return 1;\n"
    "            o += gl;\n"
    "        } else { if (get_bitmap(S, in + o, blen - o, &used, S->bmA, n, n1)) return 1; o += used; }\n"
    "        if (blen - o < 1 || in[o] == 11) return 1;\n")
# the sparse form must also be reachable when the sample is too coarse to matter: nothing to change there, scan_same already says yes for mostly-unchanged blocks
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")
