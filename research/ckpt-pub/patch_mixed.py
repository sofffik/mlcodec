"""Blocks coded without a reference: exact zeros are taken out behind a bitmap, and in a 32-bit block the values that are
really 16-bit are coded apart from the rest (before, a block was narrowed only if every value was 16-bit).
usage: patch_mixed.py fdl4.c"""
import sys
C = sys.argv[1]
m = open(C, newline="").read().replace("\r\n", "\n")
def rep(a, b):
    global m
    assert m.count(a) == 1, (m.count(a), a[:90]); m = m.replace(a, b)
def cut(start, end, new):
    global m
    a = m.index(start); b = m.index(end, a); m = m[:a] + new + m[b:]

rep("uint8_t *sym, *cx, *tmp; uint16_t *words; size_t wcap; uint16_t *n16t, *n16r; } Scratch;",
    "uint8_t *sym, *cx, *tmp; uint16_t *words; size_t wcap; uint16_t *n16t, *n16r;\n                 uint8_t *mixA, *mixB, *bmA, *bmB; } Scratch;      /* mix*, bm*: values and bitmaps of the zero / mixed-width wrappers */")
rep("static size_t blk_bound(int W, size_t n) { return (W == 32 ? n * 6 : n * 4) + 70000 + 64; }",
    "/* room one block may need while it is being written: the coded values, the tables of up to three nested parts, two bitmaps */\nstatic size_t blk_bound(int W, size_t n) { return (W == 32 ? n * 6 : n * 4) + n / 4 + 4 * 70064; }")
rep("    size_t nb = (n + BLK - 1) / BLK; return HDR + nb * IDX1 + (W == 32 ? n * 6 : n * 4) + nb * 70064 + 64;",
    "    size_t nb = (n + BLK - 1) / BLK; return HDR + nb * IDX1 + (W == 32 ? n * 6 : n * 4) + n / 4 + (nb ? nb : 1) * 4 * 70064 + 64;")

cut("static size_t enc_coded(const Ctx *C, Scratch *S, size_t off, size_t n, uint8_t *out)\n{", "/* a block never takes more than its raw size plus one byte:", r'''/* ---- blocks coded without a reference: zeros and mixed widths ----
   first byte 9:  zero wrapper. u32 count of non-zero values, a bitmap (1 = non-zero) as a codes section, then the non-zero
                  values as a block of their own.
   first byte 10: 32-bit block with two kinds of values. kind (1 = low 16 bits zero, 3 = exact IEEE half), u32 count of 16-bit
                  values, a bitmap (1 = 16-bit) as a codes section, u32 size of the 16-bit part, the 16-bit part, the 32-bit part.
   Each wrapper is used at most once on the way down, and only when it saves about 1.5% of the block or more. */
#define MIX_MIN 256
static inline uint32_t hok1(uint32_t u) { uint32_t a = u & 0x7FFFFFFFu; return (uint32_t)(a == 0) | ((uint32_t)(((a >> 23) - 113u) <= 29u) & (uint32_t)((u & 0x1FFFu) == 0)); }
static inline uint16_t hcv1(uint32_t u) { uint32_t a = u & 0x7FFFFFFFu, k = 0u - (uint32_t)(a != 0); return (uint16_t)(((u >> 16) & 0x8000u) | (((a >> 13) - 0x1C000u) & k)); }
static inline uint32_t fcv1(uint32_t h) { uint32_t a = h & 0x7FFFu, k = 0u - (uint32_t)(a != 0); return ((h & 0x8000u) << 16) | (((a + 0x1C000u) << 13) & k); }
/* a byte array as a codes section: prefix codes over the bytes, or 'every byte is this one' */
static size_t put_bytes(Scratch *S, const uint8_t *restrict b, size_t n, uint8_t *restrict out)
{
    uint32_t h[NS]; uint8_t lens[NS]; size_t i, o = 0; int c, used = 0, na = 1;
    memset(h, 0, sizeof(h));
    for (i = 0; i < n; i++) h[b[i]]++;
    for (c = 0; c < NS; c++) if (h[c]) { used++; na = c + 1; }
    if (used > 1) { huff_lengths(h, NS, HMAXS, lens); huff_codes(lens, NS, S->hc[0]); out[o++] = 0; out[o++] = (uint8_t)(na - 1); memcpy(out + o, lens, (size_t)na); o += (size_t)na; o += pl_put_codes(b, n, S->hc[0], out + o); }
    else { out[o++] = 1; out[o++] = n ? b[0] : 0; }
    return o;
}
/* reads a bitmap of n bits and checks that exactly `ones` of them are set */
static int get_bitmap(Scratch *S, const uint8_t *in, size_t blen, size_t *used, uint8_t *restrict bm, size_t n, size_t ones)
{
    size_t nb = (n + 7) / 8, i, cnt = 0;
    if (pl_get_codes(S, in, blen, used, bm, nb)) return 1;
    if (n & 7) bm[nb - 1] &= (uint8_t)((1u << (n & 7)) - 1);
    for (i = 0; i < nb; i++) cnt += (size_t)__builtin_popcount(bm[i]);
    return cnt != ones;
}
/* non-zero values of s copied to d in order, bitmap filled; returns their count. d needs room for n values. */
static size_t take_nz16(const uint8_t *restrict s, size_t n, uint8_t *restrict bm, uint8_t *restrict d)
{
    size_t k = 0, i; uint16_t v; memset(bm, 0, (n + 7) / 8);
    for (i = 0; i < n; i++) { memcpy(&v, s + 2 * i, 2); memcpy(d + 2 * k, &v, 2); bm[i >> 3] |= (uint8_t)((v != 0) << (i & 7)); k += (v != 0); }
    return k;
}
static size_t take_nz32(const uint8_t *restrict s, size_t n, uint8_t *restrict bm, uint8_t *restrict d)
{
    size_t k = 0, i; uint32_t v; memset(bm, 0, (n + 7) / 8);
    for (i = 0; i < n; i++) { memcpy(&v, s + 4 * i, 4); memcpy(d + 4 * k, &v, 4); bm[i >> 3] |= (uint8_t)((v != 0) << (i & 7)); k += (v != 0); }
    return k;
}
/* the inverse: s holds the non-zero values (and one readable value after them) */
static void put_nz16(const uint8_t *restrict s, const uint8_t *restrict bm, size_t n, uint8_t *restrict d)
{
    size_t k = 0, i; uint16_t v;
    for (i = 0; i < n; i++) { unsigned bit = (bm[i >> 3] >> (i & 7)) & 1u; memcpy(&v, s + 2 * k, 2); v = (uint16_t)(v & (0u - bit)); memcpy(d + 2 * i, &v, 2); k += bit; }
}
static void put_nz32(const uint8_t *restrict s, const uint8_t *restrict bm, size_t n, uint8_t *restrict d)
{
    size_t k = 0, i; uint32_t v;
    for (i = 0; i < n; i++) { uint32_t bit = (bm[i >> 3] >> (i & 7)) & 1u; memcpy(&v, s + 4 * k, 4); v &= 0u - bit; memcpy(d + 4 * i, &v, 4); k += bit; }
}
static size_t enc_vals16(Scratch *S, const uint8_t *V, size_t n, uint8_t *out, int zdone)
{
    if (!zdone && n >= MIX_MIN) {
        size_t z = 0, i; uint16_t v;
        for (i = 0; i < n; i++) { memcpy(&v, V + 2 * i, 2); z += (v == 0); }
        if (z * 32 >= n) {                                                  /* a zero costs about nine bits in the plain coder */
            size_t n1 = take_nz16(V, n, S->bmA, S->mixA), o = 0; uint32_t n32 = (uint32_t)n1;
            out[o++] = 9; memcpy(out + o, &n32, 4); o += 4; o += put_bytes(S, S->bmA, (n + 7) / 8, out + o);
            if (n1) o += enc_vals16(S, S->mixA, n1, out + o, 1);
            memset(out + o, 0, 8); return o;
        }
    }
    return enc_block16(S, V, NULL, n, out);
}
static size_t enc_vals32(Scratch *S, const uint8_t *V, size_t n, uint8_t *out, int zdone)
{
    size_t z = 0, l = 0, h = 0, i; uint32_t u; int kind = 0;
    for (i = 0; i < n; i++) { memcpy(&u, V + 4 * i, 4); z += (u == 0); l += ((u & 0xFFFFu) == 0); h += hok1(u); }
    if (l == n) { kind = 1; cv_hi(V, S->n16t, n); }
    else if (h == n) { kind = 3; cv_hcv(V, S->n16t, n); }
    else { kind = 2; for (i = 0; i < n; i++) { memcpy(&u, V + 4 * i, 4); if (!f32_to_f16(u, &S->n16t[i])) { kind = 0; break; } } }
    if (kind) { out[0] = (uint8_t)(0x80 | kind); return 1 + enc_vals16(S, (const uint8_t *)S->n16t, n, out + 1, zdone); }
    if (n >= MIX_MIN) {
        size_t o = 0;
        if (!zdone && z * 48 >= n) {                                        /* a zero costs about 26 bits in the plain coder */
            size_t n1 = take_nz32(V, n, S->bmA, S->mixA); uint32_t n32 = (uint32_t)n1;
            out[o++] = 9; memcpy(out + o, &n32, 4); o += 4; o += put_bytes(S, S->bmA, (n + 7) / 8, out + o);
            if (n1) o += enc_vals32(S, S->mixA, n1, out + o, 1);
            memset(out + o, 0, 8); return o;
        }
        kind = l >= h ? 1 : 3;
        if ((l >= h ? l : h) * 26 >= n) {                                   /* a 16-bit value coded as 32-bit wastes about 13 bits */
            size_t ka = 0, kb = 0, lp; uint32_t n32, l32; uint8_t *restrict bm = S->bmB, *restrict b32 = S->mixB; uint16_t *restrict a16 = S->n16t;
            memset(bm, 0, (n + 7) / 8);
            for (i = 0; i < n; i++) {
                uint32_t nar; memcpy(&u, V + 4 * i, 4); nar = kind == 1 ? (uint32_t)((u & 0xFFFFu) == 0) : hok1(u);
                a16[ka] = kind == 1 ? (uint16_t)(u >> 16) : hcv1(u); memcpy(b32 + 4 * kb, &u, 4); bm[i >> 3] |= (uint8_t)(nar << (i & 7)); ka += nar; kb += !nar;
            }
            n32 = (uint32_t)ka; out[o++] = 10; out[o++] = (uint8_t)kind; memcpy(out + o, &n32, 4); o += 4; o += put_bytes(S, bm, (n + 7) / 8, out + o);
            lp = o; o += 4; o += enc_vals16(S, (const uint8_t *)a16, ka, out + o, zdone); l32 = (uint32_t)(o - lp - 4); memcpy(out + lp, &l32, 4);
            o += enc_block32(S, b32, NULL, kb, out + o);
            memset(out + o, 0, 8); return o;
        }
    }
    return enc_block32(S, V, NULL, n, out);
}
static int dec_vals16(Scratch *S, const uint8_t *in, size_t blen, uint8_t *T, size_t n, int zdone)
{
    if (blen >= 1 && in[0] == 9) {
        uint32_t n1; size_t o = 5, used;
        if (zdone || blen < 5) return 1;
        memcpy(&n1, in + 1, 4); if (n1 > n) return 1;
        if (get_bitmap(S, in + o, blen - o, &used, S->bmA, n, n1)) return 1;
        o += used;
        if (n1 && dec_vals16(S, in + o, blen - o, S->mixA, n1, 1)) return 1;
        put_nz16(S->mixA, S->bmA, n, T); return 0;
    }
    return dec_block16(S, in, blen, NULL, T, n);
}
static int dec_vals32(Scratch *S, const uint8_t *in, size_t blen, uint8_t *T, size_t n, int zdone, int hdone)
{
    size_t i, o, used; uint32_t u;
    if (blen < 1) return 1;
    if (in[0] == 9) {
        uint32_t n1;
        if (zdone || blen < 5) return 1;
        memcpy(&n1, in + 1, 4); if (n1 > n) return 1;
        o = 5; if (get_bitmap(S, in + o, blen - o, &used, S->bmA, n, n1)) return 1;
        o += used;
        if (n1 && dec_vals32(S, in + o, blen - o, S->mixA, n1, 1, hdone)) return 1;
        put_nz32(S->mixA, S->bmA, n, T); return 0;
    }
    if (in[0] == 10) {
        uint32_t na, l16; int kind; size_t ka = 0, kb = 0; const uint8_t *restrict bm = S->bmB, *restrict b32 = S->mixB; const uint16_t *restrict a16 = S->n16t;
        if (hdone || blen < 6) return 1;
        kind = in[1]; memcpy(&na, in + 2, 4);
        if ((kind != 1 && kind != 3) || na < 1 || na >= n) return 1;
        o = 6; if (get_bitmap(S, in + o, blen - o, &used, S->bmB, n, na)) return 1;
        o += used; if (blen - o < 4) return 1;
        memcpy(&l16, in + o, 4); o += 4; if (l16 > blen - o) return 1;
        if (dec_vals16(S, in + o, l16, (uint8_t *)S->n16t, na, zdone)) return 1;
        o += l16;
        if (dec_block32(S, in + o, blen - o, NULL, S->mixB, n - na)) return 1;
        for (i = 0; i < n; i++) {                                           /* both parts have one readable value after their last */
            uint32_t bit = (bm[i >> 3] >> (i & 7)) & 1u, hh = a16[ka], w; memcpy(&w, b32 + 4 * kb, 4);
            u = ((kind == 1 ? hh << 16 : fcv1(hh)) & (0u - bit)) | (w & (bit - 1u)); memcpy(T + 4 * i, &u, 4); ka += bit; kb += !bit;
        }
        return 0;
    }
    if (in[0] & 0x80) {
        int kind = in[0] & 0x7F;
        if (kind < 1 || kind > 3) return 1;
        if (dec_vals16(S, in + 1, blen - 1, (uint8_t *)S->n16t, n, zdone)) return 1;
        if (kind == 1) cv_unhi(S->n16t, T, n);
        else if (kind == 3) cv_fcv(S->n16t, T, n);
        else for (i = 0; i < n; i++) { u = f16_to_f32(S->n16t[i]); memcpy(T + 4 * i, &u, 4); }
        return 0;
    }
    return dec_block32(S, in, blen, NULL, T, n);
}
static size_t enc_coded(const Ctx *C, Scratch *S, size_t off, size_t n, uint8_t *out)
{
    if (!C->rf) return C->W == 16 ? enc_vals16(S, C->tg + off * 2, n, out, 0) : enc_vals32(S, C->tg + off * 4, n, out, 0);
    if (C->W == 16) return enc_block16(S, C->tg + off * 2, C->rf + off * 2, n, out);
    {
        const uint8_t *T = C->tg + off * 4, *R = C->rf + off * 4; size_t i; int kind = 0; uint32_t u, r = 0;
        if (!(cv_lowor(T, n) | cv_lowor(R, n))) { kind = 1; cv_hi(T, S->n16t, n); cv_hi(R, S->n16r, n); }
        else if (!(cv_bad(T, n) | cv_bad(R, n))) { kind = 3; cv_hcv(T, S->n16t, n); cv_hcv(R, S->n16r, n); }
        else {
            kind = 2;
            for (i = 0; i < n; i++) { memcpy(&u, T + 4 * i, 4); if (!f32_to_f16(u, &S->n16t[i])) { kind = 0; break; } memcpy(&r, R + 4 * i, 4); if (!f32_to_f16(r, &S->n16r[i])) { kind = 0; break; } }
        }
        if (kind) { out[0] = (uint8_t)(0x80 | kind); return 1 + enc_block16(S, (const uint8_t *)S->n16t, (const uint8_t *)S->n16r, n, out + 1); }
        return enc_block32(S, T, R, n, out);
    }
}
''')
rep('''    if (C->W == 16) return dec_block16(S, in, blen, C->rf ? C->rf + off * 2 : NULL, C->back + off * 2, n);
    if (blen < 1) return 1;
    if (in[0] & 0x80) {''', '''    if (blen < 1) return 1;
    if (C->W == 16) return (!C->rf || in[0] == 9) ? dec_vals16(S, in, blen, C->back + off * 2, n, 0) : dec_block16(S, in, blen, C->rf + off * 2, C->back + off * 2, n);
    if (!C->rf || in[0] == 9 || in[0] == 10 || ((in[0] & 0x80) && blen >= 2 && in[1] == 9)) return dec_vals32(S, in, blen, C->back + off * 4, n, 0, 0);
    if (in[0] & 0x80) {''')
rep("free(S->n16t); free(S->n16r); for (q = 0; q < NLF; q++) free(S->lane[q]); free(S); }", "free(S->n16t); free(S->n16r); free(S->mixA); free(S->mixB); free(S->bmA); free(S->bmB); for (q = 0; q < NLF; q++) free(S->lane[q]); free(S); }")
rep("    ok = S->sym && S->n16t && S->n16r && S->tmp;", "    S->mixA = (uint8_t *)malloc(c * 4 + 64); S->mixB = (uint8_t *)malloc(c * 4 + 64); S->bmA = (uint8_t *)malloc(c / 8 + 64); S->bmB = (uint8_t *)malloc(c / 8 + 64);\n    ok = S->sym && S->n16t && S->n16r && S->tmp && S->mixA && S->mixB && S->bmA && S->bmB;")
open(C, "w", newline="\n").write(m); print("zero and mixed-width wrappers are in")
