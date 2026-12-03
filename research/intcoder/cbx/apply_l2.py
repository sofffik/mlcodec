"""L2: the neighbour search keeps a certified winner for a range of scales (see the comment it writes above cx_best).
One-off patch of src_c/ggufq.c, kept as the record of the change. usage: apply_l2.py <path to ggufq.c>"""
import sys
p = sys.argv[1]; s = open(p, encoding="utf-8").read()
def sub(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:90]); s = s.replace(a, b)

sub("typedef struct { int start[8], nmax; double *Q, *P, *sc; } cxs;      /* scratch of one call: per group, the lattice point whose coefficients are held */",
    "typedef struct { int start[8], win[8], nmax; double lo[8], hi[8], sfar, *Q, *P, *sc; } cxs;      /* scratch of one call: per group, the lattice point whose\n"
    " * coefficients are held, and the neighbour certified as the winner for every scale in lo..hi; sfar = the last scale of the sub-block's candidate loop */")
sub(" * runs among those left, in list order. Outside the range where that bound holds the plain search runs. */",
    " * runs among those left, in list order. Outside the range where that bound holds the plain search runs.\n"
    " * A winner for a range of scales: neighbour j* wins alone at scale s when for every other j\n"
    " *   h_j(s) = (s Q_j - 2 P_j) - (s Q_j* - 2 P_j*) - 2^-14 S(s) / s > 0.\n"
    " * S(s) / s = sum w (qmax^2 s + 2 qmax |x| + x^2 / s) is convex in s > 0, so h_j is concave: positive at two scales, it is\n"
    " * positive at every scale between them. The candidate loop walks the scale monotonically to sfar, so a winner found\n"
    " * alone here and alone at sfar answers the later searches on the same lattice point without a scan (the range test is\n"
    " * explicit: nothing depends on the walk being monotone). The margin 2^-14 S is 64 times the float error it guards, so\n"
    " * the rounding of the double arithmetic in h_j (about 2^-50 S) cannot matter. */")
sub("        double *Q = sx->Q + (size_t)k * sx->nmax, *P = sx->P + (size_t)k * sx->nmax, *sc = sx->sc, s = (double)scale, qm = (double)(2 * c->kmax - 1), S = 0.0;\n"
    "        for (int i = 0; i < gw; i++) { double a = s * qm + fabs((double)xval[i]); S += fabs((double)w[i]) * a * a; }\n"
    "        if (s > 1e-30 && s < 1e30 && S > 1e-18 && S < 1e30) {\n"
    "            double m = 1.7e308; int cnt = 0, jm = 0;\n",
    "        double *Q = sx->Q + (size_t)k * sx->nmax, *P = sx->P + (size_t)k * sx->nmax, *sc = sx->sc, s = (double)scale, qm = (double)(2 * c->kmax - 1), S = 0.0;\n"
    "        if (sx->start[k] == start && sx->win[k] >= 0 && s >= sx->lo[k] && s <= sx->hi[k]) { gi = nb[sx->win[k] + 1]; done = 1; }   /* certified for this scale */\n"
    "        else for (int i = 0; i < gw; i++) { double a = s * qm + fabs((double)xval[i]); S += fabs((double)w[i]) * a * a; }\n"
    "        if (!done && s > 1e-30 && s < 1e30 && S > 1e-18 && S < 1e30) {\n"
    "            double m = 1.7e308; int cnt = 0, jm = 0;\n")
sub("                sx->start[k] = start;\n            }\n",
    "                sx->start[k] = start;\n            }\n            sx->win[k] = -1;\n")
sub("            if (cnt == 1) gi = nb[jm + 1];\n            else {",
    "            if (cnt == 1) {\n"
    "                double sf = sx->sfar; gi = nb[jm + 1]; sx->win[k] = jm; sx->lo[k] = sx->hi[k] = s;\n"
    "                if (sf > 1e-30 && sf < 1e30) {                   /* alone at the far end of the candidate loop too? then for every scale between */\n"
    "                    double Sf = 0.0, mf; int ok = 1;\n"
    "                    for (int i = 0; i < gw; i++) { double a = sf * qm + fabs((double)xval[i]); Sf += fabs((double)w[i]) * a * a; }\n"
    "                    if (Sf > 1e-18 && Sf < 1e30) {\n"
    "                        mf = sf * (sf * Q[jm] - 2.0 * P[jm]) + Sf * 0x1p-14;\n"
    "                        for (int j = 0; j < n; j++) if (j != jm && sf * (sf * Q[j] - 2.0 * P[j]) <= mf) { ok = 0; break; }\n"
    "                        if (ok) { if (sf < s) sx->lo[k] = sf; else sx->hi[k] = sf; }\n"
    "                    }\n"
    "                }\n"
    "            } else {")
sub("        for (int is = -c->isn; is <= c->isn; is++) {\n            float id = GA(0, (float)is, c->step, (float)c0) / den, this_scale = 1.0f / id, sumqx = 0.0f, sumq2 = 0.0f;",
    "        if (sx) { float idf = GA(0, (float)c->isn, c->step, (float)c0) / den; sx->sfar = (double)(1.0f / idf); }       /* the scale of the last candidate */\n"
    "        for (int is = -c->isn; is <= c->isn; is++) {\n            float id = GA(0, (float)is, c->step, (float)c0) / den, this_scale = 1.0f / id, sumqx = 0.0f, sumq2 = 0.0f;")
sub("    if (buf) { sx.nmax = c->nmax + 1; sx.Q = buf;", "    if (buf) { memset(&sx, 0, sizeof sx); sx.nmax = c->nmax + 1; sx.Q = buf;")
open(p, "w", encoding="utf-8", newline="\n").write(s); print("L2 applied")
