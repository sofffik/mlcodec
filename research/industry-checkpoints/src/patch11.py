D = "C:/tmp/industry/checkpoints/src/"
s = open(D + "fdl4_tpl.h").read()
def rep(s, a, b):
    assert a in s, a[:80]; return s.replace(a, b)
s = rep(s, "    memcpy(out + o, raw, rawlen); o += rawlen; memset(out + o, 0, 8);\n    return o;\n}\n\nstatic void FN(dec_block)", "    memcpy(out + o, raw, rawlen); o += rawlen; memset(out + o, 0, 8);\n    return o;\n    }\n}\n\nstatic void FN(dec_block)")
s = rep(s, "int fast = S->level == 0;", "int fast = S->level != 1;")
s = rep(s, "uint8_t map[256]; uint8_t *restrict sym = S->sym; const Dec *restrict dt = S->dec;\n", "uint8_t map[256]; uint8_t *restrict sym = S->sym; const Dec *restrict dt = S->dec;\n#if FD_W == 16\n    if (mode == 4 || mode == 5) { dec_turbo16(S, in + 1, R, T, n, mode); return; }\n#endif\n")
# single-mode fast decode: explicit inner loop over the streams so their positions stay in registers
a = s.index("        const uint16_t *restrict h0 = S->ht[0];"); b = s.index("static size_t FN(enc_block)")
b = s.rindex("    }\n}\n", a, b)
new = '''        const uint16_t *restrict h0 = S->ht[0];
#pragma clang loop vectorize(disable) interleave(disable)
        for (i = 0; i + NLF <= n; i += NLF)
            for (q = 0; q < NLF; q++) {
                uint64_t w; unsigned e, cl; uint32_t v;
                memcpy(&w, lp[q] + (bp[q] >> 3), 8); w >>= (bp[q] & 7);
                e = h0[w & ((1u << HMAXS) - 1)]; cl = e >> 8; v = (uint32_t)(w >> cl) & ((1u << (SK + 1)) - 1); bp[q] += cl + SK + 1;
                FN(wr)(T, i + q, ((v & 1u) << (FD_W - 1)) | ((e & 255u) << SK) | (v >> 1));
            }
        for (; i < n; i++) {
            uint64_t w; unsigned e, cl; uint32_t v; q = (int)(i & (NLF - 1));
            memcpy(&w, lp[q] + (bp[q] >> 3), 8); w >>= (bp[q] & 7);
            e = h0[w & ((1u << HMAXS) - 1)]; cl = e >> 8; v = (uint32_t)(w >> cl) & ((1u << (SK + 1)) - 1); bp[q] += cl + SK + 1;
            FN(wr)(T, i, ((v & 1u) << (FD_W - 1)) | ((e & 255u) << SK) | (v >> 1));
        }
'''
s = s[:a] + new + s[b:]
open(D + "fdl4_tpl.h", "w").write(s)
m = open(D + "fdl4.c").read()
m = rep(m, "#define SCALE 11", "#define HMAXT 9              /* longest prefix code, turbo DELTA (512 entries per class) */\n#define MAXOWNT 15           /* classes with their own table in turbo DELTA */\n#define SCALE 11")
m = rep(m, "typedef struct { uint32_t hd[4][NC][NSD], hs[4][64][NS], hm[MAXOWN + 1][NSD];", "typedef struct { uint32_t hd[4][NC][NSD], hs[4][64][NS], hm[MAXOWN + 1][NSD], hT[4][NC][NS], hm2[MAXOWNT + 1][NS];")
m = rep(m, "/* level 0 = fast (prefix codes where they cost at most 3% more), 1 = compact (rANS everywhere) */", "/* level 0 = fast (prefix codes where they cost at most 3% more), 1 = compact (rANS everywhere),\n   2 = turbo (16-bit values: one coded byte + one raw byte per value; other data as level 0) */")
# fast detection and conversion of 16-bit values stored as float32
a = m.index("static size_t enc_job(const Ctx *C, Scratch *S, size_t off, size_t n, uint8_t *out)"); b = m.index("static void *work(void *arg)")
new = '''/* IEEE halves stored as float32, normal numbers and zeros only: branch-free test and conversions (kind 3) */
static inline uint32_t hok(uint32_t u) { uint32_t a = u & 0x7FFFFFFFu; return (uint32_t)(a == 0) | ((uint32_t)(((a >> 23) - 113u) <= 29u) & (uint32_t)((u & 0x1FFFu) == 0)); }
static inline uint16_t hcv(uint32_t u) { uint32_t a = u & 0x7FFFFFFFu, nz = a != 0; return (uint16_t)(((u >> 16) & 0x8000u) | (nz * ((((a >> 23) - 112u) << 10) | ((a >> 13) & 0x3FFu)))); }
static inline uint32_t fcv(uint16_t h) { uint32_t a = h & 0x7FFFu, nz = a != 0; return ((uint32_t)(h & 0x8000u) << 16) | (nz * ((((a >> 10) + 112u) << 23) | ((a & 0x3FFu) << 13))); }
static size_t enc_job(const Ctx *C, Scratch *S, size_t off, size_t n, uint8_t *out)
{
    if (C->W == 16) return enc_block16(S, C->tg + off * 2, C->rf ? C->rf + off * 2 : NULL, n, out);
    {
        const uint8_t *T = C->tg + off * 4, *R = C->rf ? C->rf + off * 4 : NULL; size_t i; int kind = 0; uint32_t u, r = 0, lowor = 0, ok = 1;
        for (i = 0; i < n; i++) { memcpy(&u, T + 4 * i, 4); lowor |= u; }
        if (R) for (i = 0; i < n; i++) { memcpy(&r, R + 4 * i, 4); lowor |= r; }
        if (!(lowor & 0xFFFF)) {
            kind = 1;
            for (i = 0; i < n; i++) { memcpy(&u, T + 4 * i, 4); S->n16t[i] = (uint16_t)(u >> 16); }
            if (R) for (i = 0; i < n; i++) { memcpy(&r, R + 4 * i, 4); S->n16r[i] = (uint16_t)(r >> 16); }
        } else {
            for (i = 0; i < n; i++) { memcpy(&u, T + 4 * i, 4); ok &= hok(u); }
            if (ok && R) for (i = 0; i < n; i++) { memcpy(&r, R + 4 * i, 4); ok &= hok(r); }
            if (ok) {
                kind = 3;
                for (i = 0; i < n; i++) { memcpy(&u, T + 4 * i, 4); S->n16t[i] = hcv(u); }
                if (R) for (i = 0; i < n; i++) { memcpy(&r, R + 4 * i, 4); S->n16r[i] = hcv(r); }
            } else {
                kind = 2;
                for (i = 0; i < n; i++) { memcpy(&u, T + 4 * i, 4); if (!f32_to_f16(u, &S->n16t[i])) { kind = 0; break; } if (R) { memcpy(&r, R + 4 * i, 4); if (!f32_to_f16(r, &S->n16r[i])) { kind = 0; break; } } }
            }
        }
        if (kind) { out[0] = (uint8_t)(0x80 | kind); return 1 + enc_block16(S, (const uint8_t *)S->n16t, R ? (const uint8_t *)S->n16r : NULL, n, out + 1); }
        return enc_block32(S, T, R, n, out);
    }
}
static void dec_job(const Ctx *C, Scratch *S, const uint8_t *in, size_t off, size_t n)
{
    if (C->W == 16) { dec_block16(S, in, C->rf ? C->rf + off * 2 : NULL, C->back + off * 2, n); return; }
    if (in[0] & 0x80) {
        int kind = in[0] & 0x7F; size_t i; const uint8_t *R = C->rf ? C->rf + off * 4 : NULL; uint32_t r, u; uint8_t *restrict B = C->back + off * 4;
        if (R) {
            if (kind == 1) for (i = 0; i < n; i++) { memcpy(&r, R + 4 * i, 4); S->n16r[i] = (uint16_t)(r >> 16); }
            else if (kind == 3) for (i = 0; i < n; i++) { memcpy(&r, R + 4 * i, 4); S->n16r[i] = hcv(r); }
            else for (i = 0; i < n; i++) { memcpy(&r, R + 4 * i, 4); f32_to_f16(r, &S->n16r[i]); }
        }
        dec_block16(S, in + 1, R ? (const uint8_t *)S->n16r : NULL, (uint8_t *)S->n16t, n);
        if (kind == 1) for (i = 0; i < n; i++) { u = (uint32_t)S->n16t[i] << 16; memcpy(B + 4 * i, &u, 4); }
        else if (kind == 3) for (i = 0; i < n; i++) { u = fcv(S->n16t[i]); memcpy(B + 4 * i, &u, 4); }
        else for (i = 0; i < n; i++) { u = f16_to_f32(S->n16t[i]); memcpy(B + 4 * i, &u, 4); }
    } else dec_block32(S, in, C->rf ? C->rf + off * 4 : NULL, C->back + off * 4, n);
}
'''
m = m[:a] + new + m[b:]
open(D + "fdl4.c", "w").write(m); print("patched")
