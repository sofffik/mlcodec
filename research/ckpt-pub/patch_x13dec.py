p = "C:/tmp/mlcodec-pkg/src_c/fdl4_tpl.h"; s = open(p, encoding="utf-8").read()
a = s.index("    for (i = 0; i < n; i++) { unsigned q = ((unsigned)sym[i] & (XH - 1)) >> 2; bits += q ? q - 1 : 0; }\n    if ((bits + 7) / 8 > blen - (size_t)(raw - in)) return 1;")
b = s.index("    return 0;\n}\n#undef XSH")
new = """    {   /* per symbol: how many raw bits follow, and the leading bits of z already shifted into place; the sign flip moved to the sign bit */
        uint8_t lt[256]; uint64_t ht[256]; uint32_t ft[256]; unsigned sv;
        for (sv = 0; sv < 256; sv++) {
            unsigned s2 = sv & (XH - 1), q = s2 >> 2, ln = q ? q - 1 : 0, hi = q ? (4u | (s2 & 3u)) : s2;
            lt[sv] = (uint8_t)ln; ht[sv] = (uint64_t)hi << ln; ft[sv] = ((sv >> XSH) & 1u) << (FD_W - 1);
        }
        for (i = 0; i < n; i++) bits += lt[sym[i]];              /* raw bits this block will read: they must be there */
        if ((bits + 7) / 8 > blen - (size_t)(raw - in)) return 1;
#pragma clang loop vectorize(disable) interleave(disable)
        for (i = 0; i < n; i++) {
            uint32_t r = FN(rd)(R, i); unsigned sv2 = sym[i], ln = lt[sv2]; uint64_t w, z; int64_t d;
            memcpy(&w, raw + (bp >> 3), 8); z = ht[sv2] | ((w >> (bp & 7)) & (((uint64_t)1 << ln) - 1)); bp += ln;
            d = (int64_t)(z >> 1) ^ -(int64_t)(z & 1);
            FN(wr)(T, i, ((r ^ ft[sv2]) & ~(uint32_t)MAGMASK & (FD_W == 16 ? 0xFFFFu : 0xFFFFFFFFu)) | ((uint32_t)((int64_t)(r & MAGMASK) + d) & MAGMASK));
        }
    }
"""
s = s[:a] + new + s[b:]
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("ok")
