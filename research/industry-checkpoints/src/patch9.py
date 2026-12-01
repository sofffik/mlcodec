"""fastdelta4 variants selectable at compile time:
   -DNL=4|8      number of interleaved rANS states
   -DMERGED=1    SINGLE mode with one table: decode table with symbol, frequency and offset in one 32-bit entry (one load per symbol)
Applied to the clean masters (fd4_tpl.bak / fastdelta4.bak), then patch6 (profiling hooks) is re-applied."""
D = "C:/tmp/industry/checkpoints/src/"
def rep(s, a, b, cnt=1):
    assert s.count(a) >= 1, a[:70]; return s.replace(a, b)
s = open(D + "fd4_tpl.bak").read()
# ---- encoder: NL states
a = s.index("        uint16_t *restrict p = S->words + S->wcap; uint32_t x0 = RL"); b = s.index("        len = (uint32_t)((S->words + S->wcap - p) * 2);")
s = s[:a] + """        uint16_t *restrict p = S->words + S->wcap; uint32_t len, x[NL]; const Enc (*restrict en)[NS] = (const Enc (*)[NS])S->enc; int q;
#define ENT(ii) (&en[map[cx[ii]]][sym[ii]])
        for (q = 0; q < NL; q++) x[q] = RL;
        i = n;
        while (i & (NL - 1)) { i--; x[i & (NL - 1)] = put16(x[i & (NL - 1)], &p, ENT(i)); }
        while (i) { i -= NL; for (q = NL; q-- > 0;) x[q] = put16(x[q], &p, ENT(i + q)); }
#undef ENT
        memcpy(out + o, x, 4 * NL); o += 4 * NL;
""" + s[b:]
# ---- decoder: NL states + merged table
s = rep(s, "uint32_t len, x[4], x0, x1, x2, x3; const uint8_t *p, *raw; uint8_t map[256];", "uint32_t len, x[NL]; const uint8_t *p, *raw; uint8_t map[256]; int q_, one = -1;")
s = rep(s, "        for (s = 0; s < NS; s++) { d->fc[s] = (uint32_t)fq[s] | ((uint32_t)cum << 16); for (q = 0; q < fq[s]; q++) d->slot[cum + q] = (uint8_t)s; cum += fq[s]; }\n    }",
        "        for (s = 0; s < NS; s++) { d->fc[s] = (uint32_t)fq[s] | ((uint32_t)cum << 16); for (q = 0; q < fq[s]; q++) { d->slot[cum + q] = (uint8_t)s; if (MERGED && used == 1) S->mt[cum + q] = (uint32_t)s | ((uint32_t)fq[s] << 8) | ((uint32_t)q << 20); } cum += fq[s]; }\n        one = c;\n    }")
a = s.index("    memcpy(x, in + o, 16); o += 16; memcpy(&len, in + o, 4);"); b = s.index("    if (mode == 0) {\n        size_t bp = 0;")
s = s[:a] + """    memcpy(x, in + o, 4 * NL); o += 4 * NL; memcpy(&len, in + o, 4); o += 4; p = in + o; raw = p + len;
#define TAB(ii) (&dt[map[mode ? (X ? X[ii] : 0u) : EF(FN(rd)(R, ii))]])
    if (MERGED && mode == 1 && used == 1 && map[X ? 255 : 0] == one && !X) {
        const uint32_t *restrict mt = S->mt;
        for (i = 0; i + NL <= n; i += NL) for (q_ = 0; q_ < NL; q_++) x[q_] = getm(x[q_], &p, mt, &sym[i + q_]);
        for (; i < n; i++) x[i & (NL - 1)] = getm(x[i & (NL - 1)], &p, mt, &sym[i]);
    } else {
        for (i = 0; i + NL <= n; i += NL) for (q_ = 0; q_ < NL; q_++) x[q_] = get16(x[q_], &p, TAB(i + q_), &sym[i + q_]);
        for (; i < n; i++) x[i & (NL - 1)] = get16(x[i & (NL - 1)], &p, TAB(i), &sym[i]);
    }
#undef TAB
""" + s[b:]
open(D + "fd4_tpl.bak", "w").write(s)
m = open(D + "fastdelta4.bak").read()
m = rep(m, "#define SCALE 11", "#ifndef NL\n#define NL 4\n#endif\n#ifndef MERGED\n#define MERGED 0\n#endif\n#define SCALE 11")
m = rep(m, "Enc enc[NC][NS]; Dec dec[NC];", "Enc enc[NC][NS]; Dec dec[NC]; uint32_t mt[TOT];")
m = rep(m, "/* log2 in 16.16 fixed point", """/* SINGLE mode, one table: symbol | frequency << 8 | (slot - start) << 20 in one entry */
static inline uint32_t getm(uint32_t v, const uint8_t **p, const uint32_t *mt, uint8_t *sym)
{
    uint32_t e = mt[v & (TOT - 1)], lt; uint16_t w;
    v = ((e >> 8) & 0xFFF) * (v >> SCALE) + (e >> 20);
    memcpy(&w, *p, 2); lt = v < RL; v = (v << (lt << 4)) | (w & (0u - lt)); *p += 2 * lt; *sym = (uint8_t)e; return v;
}
/* log2 in 16.16 fixed point""")
open(D + "fastdelta4.bak", "w").write(m)
print("ok")
