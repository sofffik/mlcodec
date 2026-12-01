D = "C:/tmp/industry/checkpoints/src/"; m = open(D + "fdl4.c").read()
def rep(a, b):
    global m
    assert a in m, a[:80]; m = m.replace(a, b)
a = m.index("static void dec_job(const Ctx *C, Scratch *S, const uint8_t *in, size_t off, size_t n)"); b = m.index("static void *work(void *arg)")
new = '''static int dec_job(const Ctx *C, Scratch *S, const uint8_t *in, size_t blen, size_t off, size_t n)
{
    if (C->W == 16) return dec_block16(S, in, blen, C->rf ? C->rf + off * 2 : NULL, C->back + off * 2, n);
    if (blen < 1) return 1;
    if (in[0] & 0x80) {
        int kind = in[0] & 0x7F; size_t i; const uint8_t *R = C->rf ? C->rf + off * 4 : NULL; uint32_t r, u; uint8_t *B = C->back + off * 4;
        if (kind < 1 || kind > 3) return 1;
        if (R) {
            if (kind == 1) cv_hi(R, S->n16r, n);
            else if (kind == 3) cv_hcv(R, S->n16r, n);
            else for (i = 0; i < n; i++) { memcpy(&r, R + 4 * i, 4); S->n16r[i] = 0; f32_to_f16(r, &S->n16r[i]); }
        }
        if (dec_block16(S, in + 1, blen - 1, R ? (const uint8_t *)S->n16r : NULL, (uint8_t *)S->n16t, n)) return 1;
        if (kind == 1) cv_unhi(S->n16t, B, n);
        else if (kind == 3) cv_fcv(S->n16t, B, n);
        else for (i = 0; i < n; i++) { u = f16_to_f32(S->n16t[i]); memcpy(B + 4 * i, &u, 4); }
        return 0;
    }
    return dec_block32(S, in, blen, C->rf ? C->rf + off * 4 : NULL, C->back + off * 4, n);
}
'''
m = m[:a] + new + m[b:]
rep('''            uint64_t a64; uint32_t l32; memcpy(&a64, C->index + j * IDX, 8); memcpy(&l32, C->index + j * IDX + 8, 4);
            if (a64 + l32 > C->inlen) { C->err = 3; break; }
            dec_job(C, S, C->in + a64, off, n);''',
'''            uint64_t a64; uint32_t l32; const uint8_t *bp_; memcpy(&a64, C->index + j * IDX, 8); memcpy(&l32, C->index + j * IDX + 8, 4);
            if (a64 > C->inlen || l32 > C->inlen - a64 || l32 > bb) { C->err = 3; break; }
            bp_ = C->in + a64;
            if (C->inlen - a64 - l32 < PADB) {                  /* decoders may look a few bytes past a stream: give the last blocks a padded copy */
                if (!pad) pad = (uint8_t *)malloc(bb + PADB);
                if (!pad) { C->err = 1; break; }
                memcpy(pad, bp_, l32); memset(pad + l32, 0, PADB); bp_ = pad;
            }
            if (dec_job(C, S, bp_, l32, off, n)) { C->err = 4; break; }''')
rep("Scratch *S = (Scratch *)malloc(sizeof(Scratch)); uint8_t *buf = NULL;", "Scratch *S = (Scratch *)malloc(sizeof(Scratch)); uint8_t *buf = NULL, *pad = NULL;")
rep("free(S->n16t); free(S->n16r); free(buf);", "free(S->n16t); free(S->n16r); free(buf); free(pad);")
rep("#define HDR 24", "#define PADB 64\n#define HDR 24")
# f16_to_f32: the subnormal loop must not spin on a zero mantissa (cannot happen for valid input; guard anyway)
rep("    if (n64 != n || !b64 || b64 > BLK) return 2;", "    if (n64 != n || !b64 || b64 > BLK || (n && b64 != (n < BLK ? n : BLK))) return 2;")
open(D + "fdl4.c", "w").write(m); print("library patched")
