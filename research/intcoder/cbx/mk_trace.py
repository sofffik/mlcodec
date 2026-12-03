import os
here = os.path.dirname(os.path.abspath(__file__))
s = open(os.path.join(here, "iq2_tail.c")).read()
a = s.index("EXPORT int iq2xxs_requant"); body = s[a:]
t = body.replace("iq2xxs_requant(const float *ref, int64_t nblk, const float *qwa, uint64_t fz, uint64_t gz, uint8_t *out)", "iq2xxs_trace(const float *ref, int64_t nblk, const float *qwa, uint64_t fz, uint64_t gz, uint8_t *out, int tib)")
t = t.replace("if (sumq2 > 0 && sumqx * sumqx > best * sumq2) {", 'if (ib == tib) { int g[4]; for (int k = 0; k < 4; k++) { int u = 0; for (int i = 0; i < 8; i++) u |= Laux[8 * k + i] << (2 * i); g[k] = XM[u]; } printf("TR is %3d id %.9g sumqx %.9g sumq2 %.9g lhs %.9g rhs %.9g rows %d %d %d %d\\n", is, id, sumqx, sumq2, sumqx * sumqx, best * sumq2, g[0], g[1], g[2], g[3]); }\n                if (sumq2 > 0 && sumqx * sumqx > best * sumq2) {')
t = t.replace("scale = z_qp(fz, 32, kMaxQ + 1, xval, Li, weight); eff_max = scale * (float)kMaxQ;", 'scale = z_qp(fz, 32, kMaxQ + 1, xval, Li, weight); eff_max = scale * (float)kMaxQ; if (ib == tib) printf("TR start scale %.9g eff_max %.9g max %.9g\\n", scale, eff_max, max);')
t = t.replace("if (sumq2 > 0) scale = sumqx / sumq2;\n            }", 'if (sumq2 > 0) scale = sumqx / sumq2;\n                if (ib == tib) printf("TR final refit scale %.9g (1/id was %.9g)\\n", scale, 1.0f / id);\n            }')
assert t.count("TR ") == 3
open(os.path.join(here, "iq2_tail2.c"), "w", newline="\n").write(s + "\n#include <stdio.h>\n" + t)
