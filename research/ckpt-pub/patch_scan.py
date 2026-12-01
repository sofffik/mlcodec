"""Zero / mixed-width wrappers, second pass:
  - a look at 64 values of every 1024 decides whether the full count over the block is worth its pass (round 27: the
    unconditional count cost 6-20% of single encode on plain data);
  - the split and join loops work on eight values at a time, with one test for a group that is all of one kind."""
p = "C:/tmp/mlcodec-pkg/src_c/fdl4.c"; s = open(p, encoding="utf-8").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:70]); s = s.replace(a, b)

i = s.index("/* non-zero values of s copied to d in order, bitmap filled; returns their count. d needs room for n values. */")
j = s.index("static size_t enc_vals16(Scratch *S, const uint8_t *V, size_t n, uint8_t *out, int zdone)")
s = s[:i] + r'''/* non-zero values of s copied to d in order, bitmap filled; returns their count. d needs room for n values.
   Eight values at a time: a group that is all zero or all non-zero (whole rows usually are) costs one test. */
static size_t take_nz16(const uint8_t *restrict s, size_t n, uint8_t *restrict bm, uint8_t *restrict d)
{
    size_t k = 0, i = 0, g, ng = n / 8; unsigned j, m; uint16_t v[8], w;
    for (g = 0; g < ng; g++, i += 8) {
        memcpy(v, s + 2 * i, 16); m = 0;
        for (j = 0; j < 8; j++) m |= (unsigned)(v[j] != 0) << j;
        bm[g] = (uint8_t)m;
        if (m == 0xFF) { memcpy(d + 2 * k, v, 16); k += 8; }
        else if (m) for (j = 0; j < 8; j++) { memcpy(d + 2 * k, &v[j], 2); k += (m >> j) & 1u; }
    }
    if (n & 7) { m = 0; for (j = 0; i < n; i++, j++) { memcpy(&w, s + 2 * i, 2); memcpy(d + 2 * k, &w, 2); m |= (unsigned)(w != 0) << j; k += (w != 0); } bm[ng] = (uint8_t)m; }
    return k;
}
static size_t take_nz32(const uint8_t *restrict s, size_t n, uint8_t *restrict bm, uint8_t *restrict d)
{
    size_t k = 0, i = 0, g, ng = n / 8; unsigned j, m; uint32_t v[8], w;
    for (g = 0; g < ng; g++, i += 8) {
        memcpy(v, s + 4 * i, 32); m = 0;
        for (j = 0; j < 8; j++) m |= (unsigned)(v[j] != 0) << j;
        bm[g] = (uint8_t)m;
        if (m == 0xFF) { memcpy(d + 4 * k, v, 32); k += 8; }
        else if (m) for (j = 0; j < 8; j++) { memcpy(d + 4 * k, &v[j], 4); k += (m >> j) & 1u; }
    }
    if (n & 7) { m = 0; for (j = 0; i < n; i++, j++) { memcpy(&w, s + 4 * i, 4); memcpy(d + 4 * k, &w, 4); m |= (unsigned)(w != 0) << j; k += (w != 0); } bm[ng] = (uint8_t)m; }
    return k;
}
/* the inverse: s holds the non-zero values (and one readable value after them) */
static void put_nz16(const uint8_t *restrict s, const uint8_t *restrict bm, size_t n, uint8_t *restrict d)
{
    size_t k = 0, i = 0, g, ng = n / 8; unsigned j, m; uint16_t v;
    for (g = 0; g < ng; g++, i += 8) {
        m = bm[g];
        if (m == 0xFF) { memcpy(d + 2 * i, s + 2 * k, 16); k += 8; }
        else if (!m) memset(d + 2 * i, 0, 16);
        else for (j = 0; j < 8; j++) { unsigned bit = (m >> j) & 1u; memcpy(&v, s + 2 * k, 2); v = (uint16_t)(v & (0u - bit)); memcpy(d + 2 * (i + j), &v, 2); k += bit; }
    }
    for (; i < n; i++) { unsigned bit = (bm[i >> 3] >> (i & 7)) & 1u; memcpy(&v, s + 2 * k, 2); v = (uint16_t)(v & (0u - bit)); memcpy(d + 2 * i, &v, 2); k += bit; }
}
static void put_nz32(const uint8_t *restrict s, const uint8_t *restrict bm, size_t n, uint8_t *restrict d)
{
    size_t k = 0, i = 0, g, ng = n / 8; unsigned j, m; uint32_t v;
    for (g = 0; g < ng; g++, i += 8) {
        m = bm[g];
        if (m == 0xFF) { memcpy(d + 4 * i, s + 4 * k, 32); k += 8; }
        else if (!m) memset(d + 4 * i, 0, 32);
        else for (j = 0; j < 8; j++) { uint32_t bit = (m >> j) & 1u; memcpy(&v, s + 4 * k, 4); v &= 0u - bit; memcpy(d + 4 * (i + j), &v, 4); k += bit; }
    }
    for (; i < n; i++) { uint32_t bit = (bm[i >> 3] >> (i & 7)) & 1u; memcpy(&v, s + 4 * k, 4); v &= 0u - bit; memcpy(d + 4 * i, &v, 4); k += bit; }
}
/* A look at 64 values out of every 1024: is a count over the whole block worth its pass? The thresholds are half of
   those the count itself uses, so a block that would get a wrapper is practically never passed over; a block of fewer
   than SCAN_MIN values is always counted. */
#define SCAN_MIN 16384
static int scan16(const uint8_t *restrict V, size_t n)
{
    size_t z = 0, c = 0, b, i; uint16_t v;
    if (n < SCAN_MIN) return 1;
    for (b = 0; b + 64 <= n; b += 1024) { for (i = b; i < b + 64; i++) { memcpy(&v, V + 2 * i, 2); z += (v == 0); } c += 64; }
    return z * 64 >= c;
}
static int scan32(const uint8_t *restrict V, size_t n)
{
    size_t z = 0, l = 0, h = 0, c = 0, b, i; uint32_t u;
    if (n < SCAN_MIN) return 1;
    for (b = 0; b + 64 <= n; b += 1024) { for (i = b; i < b + 64; i++) { memcpy(&u, V + 4 * i, 4); z += (u == 0); l += ((u & 0xFFFFu) == 0); h += hok1(u); } c += 64; }
    return l == c || h == c || z * 96 >= c || (l >= h ? l : h) * 52 >= c;
}
''' + s[j:]

rep("    if (!zdone && n >= MIX_MIN) {\n        size_t z = 0, i; uint16_t v;\n        for (i = 0; i < n; i++) { memcpy(&v, V + 2 * i, 2); z += (v == 0); }",
    "    if (!zdone && n >= MIX_MIN && scan16(V, n)) {\n        size_t z = 0, i; uint16_t v;\n        for (i = 0; i < n; i++) { memcpy(&v, V + 2 * i, 2); z += (v == 0); }")
rep("    for (i = 0; i < n; i++) { memcpy(&u, V + 4 * i, 4); z += (u == 0); l += ((u & 0xFFFFu) == 0); h += hok1(u); }\n    if (l == n) { kind = 1;",
    "    if (scan32(V, n)) for (i = 0; i < n; i++) { memcpy(&u, V + 4 * i, 4); z += (u == 0); l += ((u & 0xFFFFu) == 0); h += hok1(u); }\n    if (l == n) { kind = 1;")
rep('''            memset(bm, 0, (n + 7) / 8);
            for (i = 0; i < n; i++) {
                uint32_t nar; memcpy(&u, V + 4 * i, 4); nar = kind == 1 ? (uint32_t)((u & 0xFFFFu) == 0) : hok1(u);
                a16[ka] = kind == 1 ? (uint16_t)(u >> 16) : hcv1(u); memcpy(b32 + 4 * kb, &u, 4); bm[i >> 3] |= (uint8_t)(nar << (i & 7)); ka += nar; kb += !nar;
            }
''', '''            size_t g, ng = n / 8; unsigned j, m; uint32_t v[8];
            for (g = 0, i = 0; g < ng; g++, i += 8) {                       /* eight values at a time, as in take_nz32 */
                memcpy(v, V + 4 * i, 32); m = 0;
                if (kind == 1) for (j = 0; j < 8; j++) m |= (unsigned)((v[j] & 0xFFFFu) == 0) << j;
                else for (j = 0; j < 8; j++) m |= (unsigned)hok1(v[j]) << j;
                bm[g] = (uint8_t)m;
                if (m == 0xFF) { if (kind == 1) for (j = 0; j < 8; j++) a16[ka + j] = (uint16_t)(v[j] >> 16); else for (j = 0; j < 8; j++) a16[ka + j] = hcv1(v[j]); ka += 8; }
                else if (!m) { memcpy(b32 + 4 * kb, v, 32); kb += 8; }
                else for (j = 0; j < 8; j++) { uint32_t nar = (m >> j) & 1u; a16[ka] = kind == 1 ? (uint16_t)(v[j] >> 16) : hcv1(v[j]); memcpy(b32 + 4 * kb, &v[j], 4); ka += nar; kb += !nar; }
            }
            if (n & 7) {
                m = 0;
                for (j = 0; i < n; i++, j++) {
                    uint32_t nar; memcpy(&u, V + 4 * i, 4); nar = kind == 1 ? (uint32_t)((u & 0xFFFFu) == 0) : hok1(u);
                    a16[ka] = kind == 1 ? (uint16_t)(u >> 16) : hcv1(u); memcpy(b32 + 4 * kb, &u, 4); m |= (unsigned)nar << j; ka += nar; kb += !nar;
                }
                bm[ng] = (uint8_t)m;
            }
''')
rep("            size_t ka = 0, kb = 0, lp; uint32_t n32, l32; uint8_t *restrict bm = S->bmB, *restrict b32 = S->mixB; uint16_t *restrict a16 = S->n16t;\n            size_t g,",
    "            size_t ka = 0, kb = 0, lp; uint32_t n32, l32; uint8_t *restrict bm = S->bmB, *restrict b32 = S->mixB; uint16_t *restrict a16 = S->n16t;\n            size_t g,")
rep('''        for (i = 0; i < n; i++) {                                           /* both parts have one readable value after their last */
            uint32_t bit = (bm[i >> 3] >> (i & 7)) & 1u, hh = a16[ka], w; memcpy(&w, b32 + 4 * kb, 4);
            u = ((kind == 1 ? hh << 16 : fcv1(hh)) & (0u - bit)) | (w & (bit - 1u)); memcpy(T + 4 * i, &u, 4); ka += bit; kb += !bit;
        }
''', '''        {
            size_t g, ng = n / 8; unsigned j, m;
            for (g = 0, i = 0; g < ng; g++, i += 8) {                       /* the bitmap's count was checked, so neither part runs out */
                m = bm[g];
                if (m == 0xFF) {
                    if (kind == 1) for (j = 0; j < 8; j++) { u = (uint32_t)a16[ka + j] << 16; memcpy(T + 4 * (i + j), &u, 4); }
                    else for (j = 0; j < 8; j++) { u = fcv1(a16[ka + j]); memcpy(T + 4 * (i + j), &u, 4); }
                    ka += 8;
                }
                else if (!m) { memcpy(T + 4 * i, b32 + 4 * kb, 32); kb += 8; }
                else for (j = 0; j < 8; j++) {                              /* both parts have one readable value after their last */
                    uint32_t bit = (m >> j) & 1u, hh = a16[ka], w; memcpy(&w, b32 + 4 * kb, 4);
                    u = ((kind == 1 ? hh << 16 : fcv1(hh)) & (0u - bit)) | (w & (bit - 1u)); memcpy(T + 4 * (i + j), &u, 4); ka += bit; kb += !bit;
                }
            }
        }
        for (; i < n; i++) {
            uint32_t bit = (bm[i >> 3] >> (i & 7)) & 1u, hh = a16[ka], w; memcpy(&w, b32 + 4 * kb, 4);
            u = ((kind == 1 ? hh << 16 : fcv1(hh)) & (0u - bit)) | (w & (bit - 1u)); memcpy(T + 4 * i, &u, 4); ka += bit; kb += !bit;
        }
''')
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")
