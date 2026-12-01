D = "C:/tmp/industry/checkpoints/src/"; s = open(D + "fdl4_tpl.h").read()
a = s.index("    for (i = 0; i + 4 * NLF <= n; i += 4 * NLF)\n        for (q = 0; q < NLF; q++) {\n            uint64_t w; unsigned used = 0, e;")
b = s.index("    for (; i < n; i++) { uint64_t w; unsigned e; q = (int)(i & (NLF - 1)); memcpy(&w, lp[q] + (bp[q] >> 3), 8);")
new = '''    /* four streams at a time, symbol by symbol across the streams, so four independent dependency chains are in flight */
    for (i = 0; i + 4 * NLF <= n; i += 4 * NLF)
        for (q = 0; q < NLF; q += 4) {
            uint64_t w[4]; unsigned used[4] = { 0, 0, 0, 0 }, e; int j;
            for (j = 0; j < 4; j++) { memcpy(&w[j], lp[q + j] + (bp[q + j] >> 3), 8); w[j] >>= (bp[q + j] & 7); }
            for (k = 0; k < 4; k++)
                for (j = 0; j < 4; j++) { size_t ii = i + (size_t)k * NLF + (size_t)(q + j); e = TB(ii)[w[j] & mask]; sym[ii] = (uint8_t)e; w[j] >>= (e >> 8); used[j] += e >> 8; }
            for (j = 0; j < 4; j++) bp[q + j] += used[j];
        }
'''
s = s[:a] + new + s[b:]
open(D + "fdl4_tpl.h", "w").write(s); print("ok")
