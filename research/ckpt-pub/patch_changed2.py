"""Mode 11, second pass: the loops for groups that mix changed and unchanged values had a branch per value; with
changes scattered at random (30% of the values) that made decode slower than before (264 against 410 MB/s).
Branch-free forms: always copy, advance by the bit; select by a mask."""
p = "C:/tmp/mlcodec-pkg/src_c/fdl4.c"; s = open(p, encoding="utf-8").read()
i = s.index("/* changed values of t and the reference values at the same places, copied out in order; bitmap filled; returns their count */")
j = s.index("/* does a sample of the block (64 values of every 1024; every value of a small block) hold at least a third of unchanged values? */")
new = r'''/* The three passes below exist for 2-byte and for 4-byte values. In a group that mixes both kinds every value is
   copied and the output position advances by the bit, so there is no branch to mispredict; the destination buffers
   have room for the one value written past the last kept one, and the sources one readable value past their end. */
#define CHANGED_PASSES(NAME, TYPE)                                                                                                 \
static size_t take_changed##NAME(const uint8_t *restrict t, const uint8_t *restrict r, size_t n, uint8_t *restrict bm, uint8_t *restrict dt, uint8_t *restrict dr) \
{                                                                                                                                  \
    const size_t wb = sizeof(TYPE); size_t k = 0, i = 0, g, ng = n / 8; unsigned j, m; TYPE a[8], b[8];                            \
    for (g = 0; g < ng; g++, i += 8) {                                                                                             \
        memcpy(a, t + i * wb, 8 * wb); memcpy(b, r + i * wb, 8 * wb); m = 0;                                                       \
        for (j = 0; j < 8; j++) m |= (unsigned)(a[j] != b[j]) << j;                                                                \
        bm[g] = (uint8_t)m;                                                                                                        \
        if (m == 0xFF) { memcpy(dt + k * wb, a, 8 * wb); memcpy(dr + k * wb, b, 8 * wb); k += 8; }                                 \
        else if (m) for (j = 0; j < 8; j++) { memcpy(dt + k * wb, &a[j], wb); memcpy(dr + k * wb, &b[j], wb); k += (m >> j) & 1u; } \
    }                                                                                                                              \
    if (n & 7) {                                                                                                                   \
        m = 0;                                                                                                                     \
        for (j = 0; i < n; i++, j++) { unsigned d; memcpy(&a[0], t + i * wb, wb); memcpy(&b[0], r + i * wb, wb); d = (unsigned)(a[0] != b[0]); memcpy(dt + k * wb, &a[0], wb); memcpy(dr + k * wb, &b[0], wb); k += d; m |= d << j; } \
        bm[ng] = (uint8_t)m;                                                                                                       \
    }                                                                                                                              \
    return k;                                                                                                                      \
}                                                                                                                                  \
static void gather_marked##NAME(const uint8_t *restrict r, const uint8_t *restrict bm, size_t n, uint8_t *restrict dr)             \
{                                                                                                                                  \
    const size_t wb = sizeof(TYPE); size_t k = 0, i = 0, g, ng = n / 8; unsigned j, m;                                             \
    for (g = 0; g < ng; g++, i += 8) {                                                                                             \
        m = bm[g];                                                                                                                 \
        if (m == 0xFF) { memcpy(dr + k * wb, r + i * wb, 8 * wb); k += 8; }                                                        \
        else if (m) for (j = 0; j < 8; j++) { memcpy(dr + k * wb, r + (i + j) * wb, wb); k += (m >> j) & 1u; }                     \
    }                                                                                                                              \
    for (; i < n; i++) { memcpy(dr + k * wb, r + i * wb, wb); k += (bm[i >> 3] >> (i & 7)) & 1u; }                                 \
}                                                                                                                                  \
static void put_changed##NAME(const uint8_t *restrict c, const uint8_t *restrict r, const uint8_t *restrict bm, size_t n, uint8_t *restrict d) \
{                                                                                                                                  \
    const size_t wb = sizeof(TYPE); size_t k = 0, i = 0, g, ng = n / 8; unsigned j, m; TYPE x, y, bit;                             \
    for (g = 0; g < ng; g++, i += 8) {                                                                                             \
        m = bm[g];                                                                                                                 \
        if (!m) memcpy(d + i * wb, r + i * wb, 8 * wb);                                                                            \
        else if (m == 0xFF) { memcpy(d + i * wb, c + k * wb, 8 * wb); k += 8; }                                                    \
        else for (j = 0; j < 8; j++) { bit = (TYPE)((m >> j) & 1u); memcpy(&x, c + k * wb, wb); memcpy(&y, r + (i + j) * wb, wb); x = (TYPE)((x & (TYPE)(0u - bit)) | (y & (TYPE)(bit - 1u))); memcpy(d + (i + j) * wb, &x, wb); k += bit; } \
    }                                                                                                                              \
    for (; i < n; i++) { bit = (TYPE)((bm[i >> 3] >> (i & 7)) & 1u); memcpy(&x, c + k * wb, wb); memcpy(&y, r + i * wb, wb); x = (TYPE)((x & (TYPE)(0u - bit)) | (y & (TYPE)(bit - 1u))); memcpy(d + i * wb, &x, wb); k += bit; } \
}
CHANGED_PASSES(16, uint16_t)
CHANGED_PASSES(32, uint32_t)
static size_t take_changed(const uint8_t *t, const uint8_t *r, size_t n, size_t wb, uint8_t *bm, uint8_t *dt, uint8_t *dr) { return wb == 2 ? take_changed16(t, r, n, bm, dt, dr) : take_changed32(t, r, n, bm, dt, dr); }
static void gather_marked(const uint8_t *r, const uint8_t *bm, size_t n, size_t wb, uint8_t *dr) { if (wb == 2) gather_marked16(r, bm, n, dr); else gather_marked32(r, bm, n, dr); }
static void put_changed(const uint8_t *c, const uint8_t *r, const uint8_t *bm, size_t n, size_t wb, uint8_t *d) { if (wb == 2) put_changed16(c, r, bm, n, d); else put_changed32(c, r, bm, n, d); }
'''
s = s[:i] + new + s[j:]
a = "static inline unsigned same_mask(const uint8_t *restrict t, const uint8_t *restrict r, size_t wb)\n"
i = s.index(a); j = s.index("/* The three passes below exist for 2-byte and for 4-byte values.")
s = s[:i] + s[j:]                       # same_mask is no longer used
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")
