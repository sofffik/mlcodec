"""profiling build: per-pass timing behind -DPROFILE (applied to clean copies fastdelta4.bak / fd4_tpl.bak)"""
import shutil
D = "C:/tmp/industry/checkpoints/src/"
shutil.copy(D + "fd4_tpl.bak", D + "fd4_tpl.h"); shutil.copy(D + "fastdelta4.bak", D + "fastdelta4.c")
s = open(D + "fd4_tpl.h").read()
def rep(s, a, b):
    assert a in s, a[:60]; return s.replace(a, b)
s = rep(s, "o += 4; p = in + o; raw = p + len;\n#define TAB(ii)", "o += 4; p = in + o; raw = p + len; PROF_T0\n#define TAB(ii)")
s = rep(s, "#undef TAB\n    if (mode == 0) {\n        size_t bp = 0;", "#undef TAB\n    PROF_ADD(prof_d1)\n    if (mode == 0) {\n        size_t bp = 0;")
s = rep(s, "            FN(wr)(T, i, ((v & 1u) << (FD_W - 1)) | (e << k) | (v >> 1));\n        }\n    }\n}", "            FN(wr)(T, i, ((v & 1u) << (FD_W - 1)) | (e << k) | (v >> 1));\n        }\n    }\n    PROF_ADD(prof_d2)\n}")
s = rep(s, "    uint8_t map[256];\n    if (R) {", "    uint8_t map[256]; PROF_T0\n    if (R) {")
s = rep(s, "    up = o; o += 2;\n    for (c = 0; c < nctx; c++) {", "    PROF_ADD(prof_e1)\n    up = o; o += 2;\n    for (c = 0; c < nctx; c++) {")
s = rep(s, "    memcpy(out + o, raw, rawlen); o += rawlen; memset(out + o, 0, 8);\n    return o;", "    PROF_ADD(prof_e2)\n    memcpy(out + o, raw, rawlen); o += rawlen; memset(out + o, 0, 8);\n    PROF_ADD(prof_e3)\n    return o;")
open(D + "fd4_tpl.h", "w").write(s)
m = open(D + "fastdelta4.c").read()
m = rep(m, '#define FD_W 16\n#include "fd4_tpl.h"', '''#ifdef PROFILE
static double now(void);
static double prof_e1, prof_e2, prof_e3, prof_d1, prof_d2;
#define PROF_T0 double pt_ = now(), pn_;
#define PROF_ADD(v) pn_ = now(); v += pn_ - pt_; pt_ = pn_;
#else
#define PROF_T0
#define PROF_ADD(v)
#endif
#define FD_W 16
#include "fd4_tpl.h"''')
k = m.rindex("    return 0;\n}")
m = m[:k] + '''#ifdef PROFILE
    { double kk = (double)(reps + 1), v = (double)N / 1e9; printf("ns per value: encode pass1 %.2f, tables+rANS %.2f, copy %.2f | decode rANS %.2f, values %.2f\\n", prof_e1 / kk / v, prof_e2 / kk / v, prof_e3 / kk / v, prof_d1 / reps / v, prof_d2 / reps / v); }
#endif
''' + m[k:]
open(D + "fastdelta4.c", "w").write(m)
print("ok")
