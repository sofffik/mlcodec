"""Blocks coded against a reference: values that did not change are marked, only the changed ones are coded (block mode 11).
Round 36 found that a tensor identical or nearly identical to its reference went through the slow compact coder even
in the fast profile (0.4 GB/s per thread against 1.2 for an ordinary difference), because that coder is the smaller one
for tiny differences. Layout: [11][count of changed values u32]; when the count is not zero: a bitmap (1 = changed) as a
byte section, then the changed values as an ordinary block coded against the reference values at the same places.
A count of zero means 'the block equals its reference'."""
p = "C:/tmp/mlcodec-pkg/src_c/fdl4.c"; s = open(p, encoding="utf-8").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:80]); s = s.replace(a, b)

old_enc = s[s.index("static size_t enc_coded(const Ctx *C, Scratch *S, size_t off, size_t n, uint8_t *out)\n"):s.index("/* a block never takes more than its raw size plus one byte")]
new_enc = r'''/* a block against its reference, the way every version so far coded it */
static size_t enc_delta(Scratch *S, int W, const uint8_t *T, const uint8_t *R, size_t n, uint8_t *out)
{
    size_t i; int kind = 0; uint32_t u, r = 0;
    if (W == 16) return enc_block16(S, T, R, n, out);
    if (!(cv_lowor(T, n) | cv_lowor(R, n))) { kind = 1; cv_hi(T, S->n16t, n); cv_hi(R, S->n16r, n); }
    else if (!(cv_bad(T, n) | cv_bad(R, n))) { kind = 3; cv_hcv(T, S->n16t, n); cv_hcv(R, S->n16r, n); }
    else {
        kind = 2;
        for (i = 0; i < n; i++) { memcpy(&u, T + 4 * i, 4); if (!f32_to_f16(u, &S->n16t[i])) { kind = 0; break; } memcpy(&r, R + 4 * i, 4); if (!f32_to_f16(r, &S->n16r[i])) { kind = 0; break; } }
    }
    if (kind) { out[0] = (uint8_t)(0x80 | kind); return 1 + enc_block16(S, (const uint8_t *)S->n16t, (const uint8_t *)S->n16r, n, out + 1); }
    return enc_block32(S, T, R, n, out);
}
static int dec_delta(Scratch *S, int W, const uint8_t *in, size_t blen, const uint8_t *R, uint8_t *B, size_t n)
{
    if (blen < 1) return 1;
    if (W == 16) return dec_block16(S, in, blen, R, B, n);
    if (in[0] & 0x80) {
        int kind = in[0] & 0x7F; size_t i; uint32_t r, u;
        if (kind < 1 || kind > 3) return 1;
        if (kind == 1) cv_hi(R, S->n16r, n);
        else if (kind == 3) cv_hcv(R, S->n16r, n);
        else for (i = 0; i < n; i++) { memcpy(&r, R + 4 * i, 4); S->n16r[i] = 0; f32_to_f16(r, &S->n16r[i]); }
        if (dec_block16(S, in + 1, blen - 1, (const uint8_t *)S->n16r, (uint8_t *)S->n16t, n)) return 1;
        if (kind == 1) cv_unhi(S->n16t, B, n);
        else if (kind == 3) cv_fcv(S->n16t, B, n);
        else for (i = 0; i < n; i++) { u = f16_to_f32(S->n16t[i]); memcpy(B + 4 * i, &u, 4); }
        return 0;
    }
    return dec_block32(S, in, blen, R, B, n);
}
/* ---- unchanged values (block mode 11) ----
   wb = bytes per value (2 or 4). Eight values at a time; a group that is all changed or all unchanged costs one test. */
static inline unsigned same_mask(const uint8_t *restrict t, const uint8_t *restrict r, size_t wb)
{
    unsigned m = 0, j;
    if (wb == 2) { uint16_t a[8], b[8]; memcpy(a, t, 16); memcpy(b, r, 16); for (j = 0; j < 8; j++) m |= (unsigned)(a[j] != b[j]) << j; }
    else { uint32_t a[8], b[8]; memcpy(a, t, 32); memcpy(b, r, 32); for (j = 0; j < 8; j++) m |= (unsigned)(a[j] != b[j]) << j; }
    return m;
}
/* changed values of t and the reference values at the same places, copied out in order; bitmap filled; returns their count */
static size_t take_changed(const uint8_t *restrict t, const uint8_t *restrict r, size_t n, size_t wb, uint8_t *restrict bm, uint8_t *restrict dt, uint8_t *restrict dr)
{
    size_t k = 0, i = 0, g, ng = n / 8; unsigned j, m;
    for (g = 0; g < ng; g++, i += 8) {
        m = same_mask(t + i * wb, r + i * wb, wb); bm[g] = (uint8_t)m;
        if (m == 0xFF) { memcpy(dt + k * wb, t + i * wb, 8 * wb); memcpy(dr + k * wb, r + i * wb, 8 * wb); k += 8; }
        else if (m) for (j = 0; j < 8; j++) if ((m >> j) & 1u) { memcpy(dt + k * wb, t + (i + j) * wb, wb); memcpy(dr + k * wb, r + (i + j) * wb, wb); k++; }
    }
    if (n & 7) { m = 0; for (j = 0; i < n; i++, j++) if (memcmp(t + i * wb, r + i * wb, wb)) { memcpy(dt + k * wb, t + i * wb, wb); memcpy(dr + k * wb, r + i * wb, wb); k++; m |= 1u << j; } bm[ng] = (uint8_t)m; }
    return k;
}
/* the reference values at the marked places (decoder) */
static void gather_marked(const uint8_t *restrict r, const uint8_t *restrict bm, size_t n, size_t wb, uint8_t *restrict dr)
{
    size_t k = 0, i = 0, g, ng = n / 8; unsigned j, m;
    for (g = 0; g < ng; g++, i += 8) {
        m = bm[g];
        if (m == 0xFF) { memcpy(dr + k * wb, r + i * wb, 8 * wb); k += 8; }
        else if (m) for (j = 0; j < 8; j++) if ((m >> j) & 1u) { memcpy(dr + k * wb, r + (i + j) * wb, wb); k++; }
    }
    for (; i < n; i++) if ((bm[i >> 3] >> (i & 7)) & 1u) { memcpy(dr + k * wb, r + i * wb, wb); k++; }
}
/* the block: a changed value where the bitmap says so, else the reference value */
static void put_changed(const uint8_t *restrict c, const uint8_t *restrict r, const uint8_t *restrict bm, size_t n, size_t wb, uint8_t *restrict d)
{
    size_t k = 0, i = 0, g, ng = n / 8; unsigned j, m;
    for (g = 0; g < ng; g++, i += 8) {
        m = bm[g];
        if (!m) memcpy(d + i * wb, r + i * wb, 8 * wb);
        else if (m == 0xFF) { memcpy(d + i * wb, c + k * wb, 8 * wb); k += 8; }
        else for (j = 0; j < 8; j++) { if ((m >> j) & 1u) { memcpy(d + (i + j) * wb, c + k * wb, wb); k++; } else memcpy(d + (i + j) * wb, r + (i + j) * wb, wb); }
    }
    for (; i < n; i++) { if ((bm[i >> 3] >> (i & 7)) & 1u) { memcpy(d + i * wb, c + k * wb, wb); k++; } else memcpy(d + i * wb, r + i * wb, wb); }
}
/* does a sample of the block (64 values of every 1024; every value of a small block) hold at least a third of unchanged values? */
static int scan_same(const uint8_t *restrict t, const uint8_t *restrict r, size_t n, size_t wb)
{
    size_t e = 0, c = 0, b, i, st = n < SCAN_MIN ? 64 : 1024;
    for (b = 0; b + 64 <= n; b += st) { for (i = b; i < b + 64; i++) e += (size_t)(memcmp(t + i * wb, r + i * wb, wb) == 0); c += 64; }
    return c && e * 3 >= c;
}
static size_t enc_coded(const Ctx *C, Scratch *S, size_t off, size_t n, uint8_t *out)
{
    size_t wb = (size_t)C->W / 8; const uint8_t *T = C->tg + off * wb, *R;
    if (!C->rf) return C->W == 16 ? enc_vals16(S, T, n, out, 0) : enc_vals32(S, T, n, out, 0);
    R = C->rf + off * wb;
    if (!memcmp(T, R, n * wb)) { out[0] = 11; memset(out + 1, 0, 12); return 5; }      /* the block equals its reference */
    if (S->level == 0 && n >= MIX_MIN && scan_same(T, R, n, wb)) {                      /* fast profile: do not send unchanged values through the coder */
        size_t n1 = take_changed(T, R, n, wb, S->bmA, S->mixA, S->mixB), o = 0; uint32_t n32 = (uint32_t)n1;
        if (n1 * 3 <= n * 2) {                                                          /* the whole block agrees with the sample */
            out[o++] = 11; memcpy(out + o, &n32, 4); o += 4; o += put_bytes(S, S->bmA, (n + 7) / 8, out + o);
            o += enc_delta(S, C->W, S->mixA, S->mixB, n1, out + o);
            memset(out + o, 0, 8); return o;
        }
    }
    return enc_delta(S, C->W, T, R, n, out);
}
'''
s = s.replace(old_enc, new_enc)

i = s.index("static int dec_job(const Ctx *C, Scratch *S, const uint8_t *in, size_t blen, size_t off, size_t n)\n"); j = s.index("/* ---- working memory: one Res per running thread", i)
s = s[:i] + r'''static int dec_job(const Ctx *C, Scratch *S, const uint8_t *in, size_t blen, size_t off, size_t n)
{
    size_t wb = (size_t)C->W / 8; uint8_t *B = C->back + off * wb;
    if (blen >= 1 && in[0] == 6) { size_t raw = n * wb; if (blen - 1 != raw) return 1; memcpy(B, in + 1, raw); return 0; }
    if (blen < 1) return 1;
    if (in[0] == 11) {                                                                  /* unchanged values marked; needs the reference */
        const uint8_t *R; uint32_t n1; size_t o = 5, used;
        if (!C->rf || blen < 5) return 1;
        R = C->rf + off * wb; memcpy(&n1, in + 1, 4);
        if (n1 > n) return 1;
        if (!n1) { memcpy(B, R, n * wb); return 0; }
        if (get_bitmap(S, in + o, blen - o, &used, S->bmA, n, n1)) return 1;
        o += used; if (blen - o < 1 || in[o] == 11) return 1;
        gather_marked(R, S->bmA, n, wb, S->mixB);
        if (dec_delta(S, C->W, in + o, blen - o, S->mixB, S->mixA, n1)) return 1;
        put_changed(S->mixA, R, S->bmA, n, wb, B); return 0;
    }
    if (C->W == 16) return (!C->rf || in[0] == 9) ? dec_vals16(S, in, blen, B, n, 0) : dec_delta(S, 16, in, blen, C->rf + off * 2, B, n);
    if (!C->rf || in[0] == 9 || in[0] == 10 || ((in[0] & 0x80) && blen >= 2 && in[1] == 9)) return dec_vals32(S, in, blen, B, n, 0, 0);
    return dec_delta(S, 32, in, blen, C->rf + off * 4, B, n);
}
''' + s[j:]
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")
