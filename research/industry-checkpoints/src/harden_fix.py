D = "C:/tmp/industry/checkpoints/src/"
s = open(D + "fdl4_tpl.h").read()
def rep(s, a, b):
    assert s.count(a) == 1, (s.count(a), a[:70]); return s.replace(a, b)
s = rep(s, "    if (!mode) { int ncls = map[255] > map[0] ? map[255] : map[0]; (void)ncls; }\n", "")
s = rep(s, "    if (!mode) { for (j = 0; j < 256; j++) if (S->decok[map[j]] != S->epoch) break; }\n", "")
s = rep(s, "    uint8_t map[256]; uint8_t *restrict sym = S->sym; const Dec *restrict dt = S->dec;\n    if (blen < 1) return 1;\n    mode = in[o++];",
           "    uint8_t map[256], have[MAXOWN + 1]; int nclsd = 0; uint8_t *restrict sym = S->sym; const Dec *restrict dt = S->dec;\n    if (blen < 1) return 1;\n    mode = in[o++]; memset(have, 0, sizeof(have));")
s = rep(s, "        memset(map, ncls, 256); for (j = 0; j < ncls; j++) map[in[o++]] = (uint8_t)j;\n        if (mode == 2) {\n            if (blen < o + (size_t)(ncls + 1) * NSDW) return 1;",
           "        memset(map, ncls, 256); for (j = 0; j < ncls; j++) map[in[o++]] = (uint8_t)j; nclsd = ncls;\n        if (mode == 2) {\n            if (blen < o + (size_t)(ncls + 1) * NSDW) return 1;")
s = rep(s, "        one = c;\n    }\n",
           "        one = c; have[c] = 1;\n    }\n    /* a class without a table in this block gets a harmless one (symbol 0 over the whole range) */\n    if (!mode) for (c = 0; c <= nclsd; c++) if (!have[c]) { Dec *d = &S->dec[c]; memset(d->fc, 0, sizeof(d->fc)); d->fc[0] = TOT; memset(d->slot, 0, TOT); }\n    if (mode && !(used == 1 && one == 0)) return 1;\n")
s = rep(s, "    if (!used) return 1;\n", "")
open(D + "fdl4_tpl.h", "w").write(s); print("fixed")
