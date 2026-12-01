D = "C:/tmp/industry/checkpoints/src/"; m = open(D + "fdl4.c").read()
def rep(a, b):
    global m
    assert a in m, a[:70]; m = m.replace(a, b)
rep("#define SCALE 11", "#ifndef NLF\n#define NLF 8                /* independent bit streams in the fast modes */\n#endif\n#define HMAXD 8              /* longest prefix code, DELTA (tables of 256 entries per class) */\n#define HMAXS 11             /* longest prefix code, SINGLE (one table of 2048 entries) */\n#define SCALE 11")
rep("Enc enc[NC][NS]; Dec dec[NC]; uint32_t mt[TOT];", "Enc enc[NC][NS]; Dec dec[NC]; uint32_t mt[TOT]; uint16_t hc[MAXOWN + 1][NS], ht[MAXOWN + 1][1 << HMAXS]; int level; uint8_t *lane[NLF];")
rep("    int W, decoding, err; size_t N, B, nblocks;", "    int W, decoding, err, level; size_t N, B, nblocks;")
rep("return enc_block16(S, C->tg + off * 2, C->rf ? C->rf + off * 2 : NULL, NULL, n, out);", "return enc_block16(S, C->tg + off * 2, C->rf ? C->rf + off * 2 : NULL, n, out);")
rep("return 1 + enc_block16(S, (const uint8_t *)S->n16t, R ? (const uint8_t *)S->n16r : NULL, NULL, n, out + 1); }", "return 1 + enc_block16(S, (const uint8_t *)S->n16t, R ? (const uint8_t *)S->n16r : NULL, n, out + 1); }")
rep("return enc_block32(S, T, R, NULL, n, out);", "return enc_block32(S, T, R, n, out);")
rep("dec_block16(S, in, C->rf ? C->rf + off * 2 : NULL, NULL, C->back + off * 2, n); return; }", "dec_block16(S, in, C->rf ? C->rf + off * 2 : NULL, C->back + off * 2, n); return; }")
rep("dec_block16(S, in + 1, R ? (const uint8_t *)S->n16r : NULL, NULL, (uint8_t *)S->n16t, n);", "dec_block16(S, in + 1, R ? (const uint8_t *)S->n16r : NULL, (uint8_t *)S->n16t, n);")
rep("} else dec_block32(S, in, C->rf ? C->rf + off * 4 : NULL, NULL, C->back + off * 4, n);", "} else dec_block32(S, in, C->rf ? C->rf + off * 4 : NULL, C->back + off * 4, n);")
rep("    S->n16t = (uint16_t *)malloc((B + 8) * 2); S->n16r = (uint16_t *)malloc((B + 8) * 2);\n    if (!C->decoding) buf = (uint8_t *)malloc(bb);",
    "    S->n16t = (uint16_t *)malloc((B + 8) * 2); S->n16r = (uint16_t *)malloc((B + 8) * 2); S->level = C->level;\n    { int q; for (q = 0; q < NLF; q++) { S->lane[q] = C->decoding ? NULL : (uint8_t *)malloc((B / NLF + 2) * 6 + 64); if (!C->decoding && !S->lane[q]) C->err = 1; } }\n    if (!C->decoding) buf = (uint8_t *)malloc(bb);")
rep("free(S->n16t); free(S->n16r); free(buf); free(S); return NULL;", "free(S->n16t); free(S->n16r); free(buf); { int q; for (q = 0; q < NLF; q++) free(S->lane[q]); } free(S); return NULL;")
rep("FDL4_API size_t fdl4_encode(int W, const void *target, const void *ref, size_t n, void *out, size_t cap, int threads)\n{",
    "/* level 0 = fast (prefix codes where they cost at most 3% more), 1 = compact (rANS everywhere) */\nFDL4_API size_t fdl4_encode2(int W, const void *target, const void *ref, size_t n, void *out, size_t cap, int threads, int level)\n{")
rep("    memset(&C, 0, sizeof(C)); C.W = W; C.N = n; C.B = B; C.nblocks = (n + B - 1) / B; C.tg = (const uint8_t *)target; C.rf = (const uint8_t *)ref;",
    "    memset(&C, 0, sizeof(C)); C.W = W; C.N = n; C.B = B; C.nblocks = (n + B - 1) / B; C.tg = (const uint8_t *)target; C.rf = (const uint8_t *)ref; C.level = level;")
rep("FDL4_API int fdl4_decode(", "FDL4_API size_t fdl4_encode(int W, const void *target, const void *ref, size_t n, void *out, size_t cap, int threads) { return fdl4_encode2(W, target, ref, n, out, cap, threads, 0); }\nFDL4_API int fdl4_decode(")
rep("o[5] = (uint8_t)NL;", "o[5] = (uint8_t)(NL | NLF << 4);"); rep("p[5] != NL)", "p[5] != (NL | NLF << 4))")
# self-test program: optional level argument, report both
rep('    if (argc > 5) reps = atoi(argv[5]);', '    if (argc > 5) reps = atoi(argv[5]);\n    if (argc > 6) level = atoi(argv[6]);')
rep("size_t nb, rn = 0, n, cap, len = 0; int W, threads = 1, reps = 3, rep;", "size_t nb, rn = 0, n, cap, len = 0; int W, threads = 1, reps = 3, rep, level = 0;")
rep("len = fdl4_encode(W, T, R, n, out, cap, threads); t0 = now() - t0;", "len = fdl4_encode2(W, T, R, n, out, cap, threads, level); t0 = now() - t0;")
rep('usage: fdl4 W target ref|- [threads] [reps]', 'usage: fdl4 W target ref|- [threads] [reps] [level 0=fast 1=compact]')
rep("#define NL 8                 /* interleaved rANS states */", "#define NL 8                 /* interleaved rANS states (must be 4 or 8; NL | NLF << 4 goes into the header) */")
open(D + "fdl4.c", "w").write(m); print("patched")
