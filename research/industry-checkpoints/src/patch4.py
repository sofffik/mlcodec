m = open("C:/tmp/industry/checkpoints/src/fastdelta4.c").read()
m = m.replace("typedef struct { uint16_t f[NS], c[NS]; uint8_t slot[TOT]; } Dec;", "#define MAXOWN 11\ntypedef struct { uint32_t fc[NS]; uint8_t slot[TOT]; } Dec;   /* fc = frequency | start << 16 */")
m = m.replace("typedef struct { uint32_t hd[4][NC][NSD], hs[4][64][NS];", "typedef struct { uint32_t hd[4][NC][NSD], hs[4][64][NS], hm[MAXOWN + 1][NSD];")
a = m.index("static inline void put16("); b = m.index("/* log2 in 16.16 fixed point")
new = """static inline uint32_t put16(uint32_t v, uint16_t *restrict *p, const Enc *e)
{
    uint32_t m = v >= e->xmax, q;
    (*p)[-1] = (uint16_t)v; *p -= m; v = m ? v >> 16 : v;
    q = (uint32_t)(((uint64_t)v * e->rcp) >> 32) >> e->shift;
    return v + e->bias + q * e->cmpl;
}
static inline uint32_t get16(uint32_t v, const uint8_t **p, const Dec *t, uint8_t *sym)
{
    uint32_t m = v & (TOT - 1), s = t->slot[m], fc = t->fc[s], lt; uint16_t w;
    v = (fc & 0xFFFF) * (v >> SCALE) + m - (fc >> 16);
    memcpy(&w, *p, 2); lt = v < RL; v = lt ? (v << 16) | w : v; *p += 2 * lt; *sym = (uint8_t)s; return v;
}
"""
m = m[:a] + new + m[b:]
open("C:/tmp/industry/checkpoints/src/fastdelta4.c", "w").write(m)
print("patched")
