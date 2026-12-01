"""add optional per-pass timing (-DPROFILE) to the block decoder and encoder"""
p = "C:/tmp/industry/checkpoints/src/fd4_tpl.h"; s = open(p).read()
s = s.replace("    x0 = x[0]; x1 = x[1]; x2 = x[2]; x3 = x[3];\n#define TAB(ii)", "    x0 = x[0]; x1 = x[1]; x2 = x[2]; x3 = x[3]; PROF_T0\n#define TAB(ii)")
s = s.replace("#undef TAB\n    if (mode == 0) {\n        size_t bp = 0;", "#undef TAB\n    PROF_ADD(prof_d1)\n    if (mode == 0) {\n        size_t bp = 0;")
s = s.replace("            FN(wr)(T, i, ((v & 1u) << (FD_W - 1)) | (e << k) | (v >> 1));\n        }\n    }\n}", "            FN(wr)(T, i, ((v & 1u) << (FD_W - 1)) | (e << k) | (v >> 1));\n        }\n    }\n    PROF_ADD(prof_d2)\n}")
s = s.replace("    uint8_t map[256];\n    if (R) {", "    uint8_t map[256]; PROF_T0\n    if (R) {")
s = s.replace("    up = o; o += 2;\n    for (c = 0; c < nctx; c++) {", "    PROF_ADD(prof_e1)\n    up = o; o += 2;\n    for (c = 0; c < nctx; c++) {")
s = s.replace("    memcpy(out + o, raw, rawlen); o += rawlen; memset(out + o, 0, 8);\n    return o;", "    PROF_ADD(prof_e2)\n    memcpy(out + o, raw, rawlen); o += rawlen; memset(out + o, 0, 8);\n    PROF_ADD(prof_e3)\n    return o;")
open(p, "w").write(s)
p = "C:/tmp/industry/checkpoints/src/fastdelta4.c"; m = open(p).read()
if "PROF_T0" not in m:
    m = m.replace("#define FD_W 16\n#include \"fd4_tpl.h\"", """#ifdef PROFILE
static double now(void);
static double prof_e1, prof_e2, prof_e3, prof_d1, prof_d2;
#define PROF_T0 double pt_ = now(), pn_;
#define PROF_ADD(v) pn_ = now(); v += pn_ - pt_; pt_ = pn_;
#else
#define PROF_T0
#define PROF_ADD(v)
#endif
#define FD_W 16
#include "fd4_tpl.h\"""")
    m = m.replace('    return 0;\n}\n', '#ifdef PROFILE\n    { double k = (double)(reps + 1), v = (double)N / 1e9; printf("ns per value: encode pass1 %.2f, tables+rANS %.2f, copy %.2f | decode rANS %.2f, values %.2f\\n", prof_e1 / k / v, prof_e2 / k / v, prof_e3 / k / v, prof_d1 / reps / v, prof_d2 / reps / v); }\n#endif\n    return 0;\n}\n')
    open(p, "w").write(m)
print("ok")
