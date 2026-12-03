"""LAB copy of src_c/ggufq.c with a rebuild hint: the packer records, for every sub-block, which scale candidate won
the search; the rebuild then evaluates that one candidate instead of 13-31. Not in the package (a format decision).
usage: mk_hintlab.py <ggufq.c> <lab copy.c>"""
import sys
src, dst = sys.argv[1:3]; s = open(src, encoding="utf-8").read()
def sub(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:80]); s = s.replace(a, b)
sub("typedef struct { int start[8], nmax; double *Q, *P, *sc; } cxs;", "typedef struct { int start[8], nmax, hmode; int8_t *hint; double *Q, *P, *sc; } cxs;      /* hmode 1: record the winning candidate of each sub-block in hint, 2: evaluate only that one */")
sub("        for (int is = -c->isn; is <= c->isn; is++) {\n",
    "        int wis = -99, is0 = -c->isn, is1 = c->isn;\n"
    "        if (sx && sx->hmode == 2) { int hv = sx->hint[ib]; if (hv == -99) { is0 = 1; is1 = 0; } else is0 = is1 = hv; }\n"
    "        for (int is = is0; is <= is1; is++) {\n")
sub("            if (is > -c->isn && !memcmp(Laux, Lprev, (size_t)sb) && !memcmp(onaux, onprev, (size_t)ngr)) continue;",
    "            if (is > is0 && !memcmp(Laux, Lprev, (size_t)sb) && !memcmp(onaux, onprev, (size_t)ngr)) continue;")
sub("            if (sumq2 > 0 && sumqx * sumqx > best * sumq2) { scale = sumqx / sumq2;", "            if (sumq2 > 0 && sumqx * sumqx > best * sumq2) { wis = is; scale = sumqx / sumq2;")
sub("        for (int k = 0; k < ngr; k++) if (!on[k]) noff++;", "        if (sx && sx->hmode == 1) sx->hint[ib] = (int8_t)wis;\n        for (int k = 0; k < ngr; k++) if (!on[k]) noff++;")
s += '''
/* LAB: as gq_cbx_requant for the IQ2 / IQ3 types, with the hints (nblk x 256 / sub-block weights, int8; -99 = no winner) */
EXPORT int gq_cbx_requant_h(int t, const float *ref, int64_t nblk, const float *qw, uint64_t fz, uint64_t gz, uint8_t *out, int8_t *hint, int hmode) {
    cbx *c = cx_of(t); int bsz, nsb; cxs sx; double *buf;
    if (!c || !c->map || c->mode == 9) return -1;
    bsz = c->t == T_IQ2_XXS ? 66 : c->t == T_IQ2_XS ? 74 : c->t == T_IQ2_S ? 82 : c->t == T_IQ3_XXS ? 98 : 110; nsb = 256 / c->sb;
    buf = (double *)malloc((size_t)17 * (size_t)(c->nmax + 1) * sizeof(double)); if (!buf) return -2;
    memset(&sx, 0, sizeof sx); sx.nmax = c->nmax + 1; sx.Q = buf; sx.P = buf + (size_t)8 * sx.nmax; sx.sc = buf + (size_t)16 * sx.nmax; sx.hmode = hmode;
    if (hmode == 1) memset(hint, -99, (size_t)nblk * (size_t)nsb);
    for (int64_t b = 0; b < nblk; b++) { sx.hint = hint + b * nsb; cx_block(c, ref + b * 256, qw ? qw + b * 256 : 0, fz, gz, out + b * bsz, &sx); }
    free(buf); return 0;
}
'''
sub("    if (buf) { sx.nmax = c->nmax + 1; sx.Q = buf;", "    if (buf) { memset(&sx, 0, sizeof sx); sx.nmax = c->nmax + 1; sx.Q = buf;")
open(dst, "w", encoding="utf-8", newline="\n").write(s); print("hint lab copy written")
