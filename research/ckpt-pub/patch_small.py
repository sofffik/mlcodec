"""Mode 11, fourth pass (after round 37).
1. The unchanged-values wrapper is used when at least HALF of the values are unchanged (was a third): at 40% unchanged it
   made the block 1.7 points bigger with no gain in speed (16.26% -> 18.00%, 902 / 1147 -> 877 / 1161 MB/s).
2. Inside the wrapper, changed values that moved only a few steps are coded as one byte each (inner mode 12): the
   step count between target and reference in ordered-integer form, zigzag, prefix-coded; a value that moved 127 steps
   or more is kept whole in a side list. Real fine-tunes cast to bfloat16 change by one or two steps where they change
   at all; the 16-bit planes coder spent 3-4 bits on such a value (round 37: fast 9.4-11.6% against compact 6.7-8.2%)."""
p = "C:/tmp/mlcodec-pkg/src_c/fdl4.c"; s = open(p, encoding="utf-8").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:80]); s = s.replace(a, b)

rep("    return c && e * 3 >= c;\n}", "    return c && e * 2 >= c;\n}")
rep("/* does a sample of the block (64 values of every 1024; every value of a small block) hold at least a third of unchanged values? */",
    "/* does a sample of the block (64 values of every 1024; every value of a small block) hold at least a half of unchanged values? */")

rep("static size_t enc_coded(const Ctx *C, Scratch *S, size_t off, size_t n, uint8_t *out)\n{\n    size_t wb = (size_t)C->W / 8; const uint8_t *T = C->tg + off * wb, *R;\n",
r'''/* ---- small steps as bytes (inner mode 12, only inside mode 11) ----
   Floats are read as ordered integers (the magnitude bits of a negative number flipped), so 'one step' is the next
   representable value. z = zigzag(target - reference); z < 255 is the symbol, 255 sends the whole target value to a
   side list. Layout: [12][count of side-list values u32][symbols as a byte section][side list, values as stored]. */
#define SMALL_NAME(W) small##W
#define SMALL_PASSES(W, UT, ST, MAG)                                                                                              \
static inline UT ord##W(UT u) { return (UT)(u ^ ((UT)(0u - (u >> (W - 1))) & (UT)MAG)); }                                          \
static size_t small_syms##W(const uint8_t *restrict t, const uint8_t *restrict r, size_t n, uint8_t *restrict sym, uint8_t *restrict esc) \
{                                                                                                                                  \
    size_t i, ne = 0; UT a, b, d, z;                                                                                               \
    for (i = 0; i < n; i++) {                                                                                                      \
        memcpy(&a, t + i * sizeof(UT), sizeof(UT)); memcpy(&b, r + i * sizeof(UT), sizeof(UT));                                    \
        d = (UT)(ord##W(a) - ord##W(b)); z = (UT)((UT)(d << 1) ^ (UT)(0u - (d >> (W - 1))));                                        \
        if (z < 255u) sym[i] = (uint8_t)z; else { sym[i] = 255; memcpy(esc + ne * sizeof(UT), &a, sizeof(UT)); ne++; }             \
    }                                                                                                                              \
    return ne;                                                                                                                     \
}                                                                                                                                  \
static void small_vals##W(const uint8_t *restrict sym, const uint8_t *restrict esc, const uint8_t *restrict r, size_t n, uint8_t *restrict t) \
{                                                                                                                                  \
    size_t i, ne = 0; UT a, b, d, z;                                                                                               \
    for (i = 0; i < n; i++) {                                                                                                      \
        z = sym[i]; memcpy(&b, r + i * sizeof(UT), sizeof(UT));                                                                    \
        d = (UT)((z >> 1) ^ (UT)(0u - (z & 1u))); a = ord##W((UT)(ord##W(b) + d));                                                  \
        if (z == 255u) { memcpy(&a, esc + ne * sizeof(UT), sizeof(UT)); ne++; }                                                    \
        memcpy(t + i * sizeof(UT), &a, sizeof(UT));                                                                                \
    }                                                                                                                              \
}
SMALL_PASSES(16, uint16_t, int16_t, 0x7FFFu)
SMALL_PASSES(32, uint32_t, int32_t, 0x7FFFFFFFu)
/* returns 0 when the block is not of this kind: more than 1 value in 64 moved far, or the symbols need more than 6 bits each */
static size_t enc_small(Scratch *S, int W, const uint8_t *T, const uint8_t *R, size_t n, uint8_t *out)
{
    size_t wb = (size_t)W / 8, ne, o = 0, c; uint32_t h[NS], n32; uint8_t lens[NS]; uint8_t *esc = (uint8_t *)S->words; uint64_t bits = 0; int used = 0;
    if (n < 16) return 0;
    ne = W == 16 ? small_syms16(T, R, n, S->ix, esc) : 0;
    if (W == 32) {                                                          /* the side list must fit the scratch: look before copying */
        size_t i, far = 0; uint32_t a, b, d, z;
        for (i = 0; i < n && far * 64 <= n; i++) { memcpy(&a, T + 4 * i, 4); memcpy(&b, R + 4 * i, 4); d = ord32(a) - ord32(b); z = (d << 1) ^ (0u - (d >> 31)); far += (z >= 255u); }
        if (far * 64 > n) return 0;
        ne = small_syms32(T, R, n, S->ix, esc);
    }
    if (ne * 64 > n) return 0;
    memset(h, 0, sizeof(h));
    for (c = 0; c < n; c++) h[S->ix[c]]++;
    for (c = 0; c < NS; c++) used += h[c] != 0;
    if (used > 1) { huff_lengths(h, NS, HMAXS, lens); for (c = 0; c < NS; c++) bits += (uint64_t)h[c] * lens[c]; }
    if (bits > 6 * (uint64_t)n) return 0;
    n32 = (uint32_t)ne; out[o++] = 12; memcpy(out + o, &n32, 4); o += 4;
    o += put_bytes(S, S->ix, n, out + o);
    memcpy(out + o, esc, ne * wb); o += ne * wb;
    return o;
}
static int dec_small(Scratch *S, int W, const uint8_t *in, size_t blen, const uint8_t *R, uint8_t *T, size_t n)
{
    size_t wb = (size_t)W / 8, o = 5, used, i, cnt = 0; uint32_t ne;
    if (blen < 5 || in[0] != 12) return 1;
    memcpy(&ne, in + 1, 4); if (ne > n) return 1;
    if (pl_get_codes(S, in + o, blen - o, &used, S->ix, n)) return 1;
    o += used;
    for (i = 0; i < n; i++) cnt += (S->ix[i] == 255);
    if (cnt != ne || blen - o < (size_t)ne * wb) return 1;
    if (W == 16) small_vals16(S->ix, in + o, R, n, T); else small_vals32(S->ix, in + o, R, n, T);
    return 0;
}
static size_t enc_coded(const Ctx *C, Scratch *S, size_t off, size_t n, uint8_t *out)
{
    size_t wb = (size_t)C->W / 8; const uint8_t *T = C->tg + off * wb, *R;
''')
rep("        if (n1 * 3 <= n * 2) {                                                          /* the whole block agrees with the sample */\n",
    "        if (n1 * 2 <= n) {                                                              /* the whole block agrees with the sample */\n")
rep("            o += enc_delta(S, C->W, S->mixA, S->mixB, n1, out + o);\n            memset(out + o, 0, 8); return o;\n",
    "            { size_t sm = enc_small(S, C->W, S->mixA, S->mixB, n1, out + o); o += sm ? sm : enc_delta(S, C->W, S->mixA, S->mixB, n1, out + o); }\n            memset(out + o, 0, 8); return o;\n")
rep("        gather_marked(R, S->bmA, n, wb, S->mixB);\n        if (dec_delta(S, C->W, in + o, blen - o, S->mixB, S->mixA, n1)) return 1;\n",
    "        gather_marked(R, S->bmA, n, wb, S->mixB);\n        if (in[o] == 12 ? dec_small(S, C->W, in + o, blen - o, S->mixB, S->mixA, n1) : dec_delta(S, C->W, in + o, blen - o, S->mixB, S->mixA, n1)) return 1;\n")
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")
