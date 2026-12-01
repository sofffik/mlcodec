D = "C:/tmp/industry/checkpoints/src/"; m = open(D + "fdl4.c").read()
a = m.index("/* IEEE halves stored as float32, normal numbers and zeros only: branch-free test and conversions (kind 3) */"); b = m.index("static void *work(void *arg)")
new = '''/* 16-bit values stored as float32. kind 1: bfloat16 in the high half. kind 3: IEEE halves, normal numbers and zeros only
   (kind 2, with subnormals / infinities, uses the slow per-value functions above). Simple loops on restrict pointers: they vectorise. */
static uint32_t cv_lowor(const uint8_t *restrict s, size_t n) { uint32_t v = 0, u; size_t i; for (i = 0; i < n; i++) { memcpy(&u, s + 4 * i, 4); v |= u; } return v & 0xFFFFu; }
static uint32_t cv_bad(const uint8_t *restrict s, size_t n)
{
    uint32_t bad = 0, u; size_t i;
    for (i = 0; i < n; i++) { uint32_t a; memcpy(&u, s + 4 * i, 4); a = u & 0x7FFFFFFFu; bad |= (uint32_t)(a != 0) & ((uint32_t)(((a >> 23) - 113u) > 29u) | (uint32_t)((u & 0x1FFFu) != 0)); }
    return bad;
}
static void cv_hi(const uint8_t *restrict s, uint16_t *restrict d, size_t n) { uint32_t u; size_t i; for (i = 0; i < n; i++) { memcpy(&u, s + 4 * i, 4); d[i] = (uint16_t)(u >> 16); } }
static void cv_hcv(const uint8_t *restrict s, uint16_t *restrict d, size_t n)
{
    uint32_t u; size_t i;
    for (i = 0; i < n; i++) { uint32_t a, k; memcpy(&u, s + 4 * i, 4); a = u & 0x7FFFFFFFu; k = 0u - (uint32_t)(a != 0); d[i] = (uint16_t)(((u >> 16) & 0x8000u) | (((a >> 13) - 0x1C000u) & k)); }
}
static void cv_unhi(const uint16_t *restrict s, uint8_t *restrict d, size_t n) { uint32_t u; size_t i; for (i = 0; i < n; i++) { u = (uint32_t)s[i] << 16; memcpy(d + 4 * i, &u, 4); } }
static void cv_fcv(const uint16_t *restrict s, uint8_t *restrict d, size_t n)
{
    uint32_t u; size_t i;
    for (i = 0; i < n; i++) { uint32_t h = s[i], a = h & 0x7FFFu, k = 0u - (uint32_t)(a != 0); u = ((h & 0x8000u) << 16) | (((a + 0x1C000u) << 13) & k); memcpy(d + 4 * i, &u, 4); }
}
static size_t enc_job(const Ctx *C, Scratch *S, size_t off, size_t n, uint8_t *out)
{
    if (C->W == 16) return enc_block16(S, C->tg + off * 2, C->rf ? C->rf + off * 2 : NULL, n, out);
    {
        const uint8_t *T = C->tg + off * 4, *R = C->rf ? C->rf + off * 4 : NULL; size_t i; int kind = 0; uint32_t u, r = 0;
        if (!(cv_lowor(T, n) | (R ? cv_lowor(R, n) : 0))) { kind = 1; cv_hi(T, S->n16t, n); if (R) cv_hi(R, S->n16r, n); }
        else if (!(cv_bad(T, n) | (R ? cv_bad(R, n) : 0))) { kind = 3; cv_hcv(T, S->n16t, n); if (R) cv_hcv(R, S->n16r, n); }
        else {
            kind = 2;
            for (i = 0; i < n; i++) { memcpy(&u, T + 4 * i, 4); if (!f32_to_f16(u, &S->n16t[i])) { kind = 0; break; } if (R) { memcpy(&r, R + 4 * i, 4); if (!f32_to_f16(r, &S->n16r[i])) { kind = 0; break; } } }
        }
        if (kind) { out[0] = (uint8_t)(0x80 | kind); return 1 + enc_block16(S, (const uint8_t *)S->n16t, R ? (const uint8_t *)S->n16r : NULL, n, out + 1); }
        return enc_block32(S, T, R, n, out);
    }
}
static void dec_job(const Ctx *C, Scratch *S, const uint8_t *in, size_t off, size_t n)
{
    if (C->W == 16) { dec_block16(S, in, C->rf ? C->rf + off * 2 : NULL, C->back + off * 2, n); return; }
    if (in[0] & 0x80) {
        int kind = in[0] & 0x7F; size_t i; const uint8_t *R = C->rf ? C->rf + off * 4 : NULL; uint32_t r, u; uint8_t *B = C->back + off * 4;
        if (R) {
            if (kind == 1) cv_hi(R, S->n16r, n);
            else if (kind == 3) cv_hcv(R, S->n16r, n);
            else for (i = 0; i < n; i++) { memcpy(&r, R + 4 * i, 4); f32_to_f16(r, &S->n16r[i]); }
        }
        dec_block16(S, in + 1, R ? (const uint8_t *)S->n16r : NULL, (uint8_t *)S->n16t, n);
        if (kind == 1) cv_unhi(S->n16t, B, n);
        else if (kind == 3) cv_fcv(S->n16t, B, n);
        else for (i = 0; i < n; i++) { u = f16_to_f32(S->n16t[i]); memcpy(B + 4 * i, &u, 4); }
    } else dec_block32(S, in, C->rf ? C->rf + off * 4 : NULL, C->back + off * 4, n);
}
'''
m = m[:a] + new + m[b:]
open(D + "fdl4.c", "w").write(m); print("ok")
