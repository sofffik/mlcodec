"""Profiling copy for the second version of the 16-bit planes coder. usage: prof3.py srcdir dstdir"""
import sys, os
src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
t = open(src + "/fdl4_tpl.h", newline="").read().replace("\r\n", "\n"); m = open(src + "/fdl4.c", newline="").read().replace("\r\n", "\n")
def rep(s, a, b):
    assert s.count(a) == 1, (s.count(a), a[:70]); return s.replace(a, b)
t = rep(t, "        step = step < 1 ? 1 : step > 32 ? 32 : step;", "        PT(0); step = step < 1 ? 1 : step > 32 ? 32 : step;")
t = rep(t, "        memset(sumL, 0, sizeof(sumL)); memset(cnt, 0, sizeof(cnt));", "        PT(1); memset(sumL, 0, sizeof(sumL)); memset(cnt, 0, sizeof(cnt));")
t = rep(t, "    for (c = 0; c < 4; c++) memset(hs[c][0], 0, sizeof(hs[c][0]));", "    PT(2); for (c = 0; c < 4; c++) memset(hs[c][0], 0, sizeof(hs[c][0]));")
t = rep(t, "    for (c = 0; c < NS; c++) { h[c] = hs[0][0][c] + hs[1][0][c] + hs[2][0][c] + hs[3][0][c]; if (h[c]) { used++; na = c + 1; } }", "    PT(3); for (c = 0; c < NS; c++) { h[c] = hs[0][0][c] + hs[1][0][c] + hs[2][0][c] + hs[3][0][c]; if (h[c]) { used++; na = c + 1; } }")
t = rep(t, "        huff_codes(lens, NS, S->hc[0]); out[o++] = 0;", "        PT(4); huff_codes(lens, NS, S->hc[0]); out[o++] = 0;")
t = rep(t, "    } else { out[o++] = 1; out[o++] = sym[0]; }\n    memset(out + o, 0, 8);", "    } else { out[o++] = 1; out[o++] = sym[0]; }\n    PT(5); memset(out + o, 0, 8);")
t = rep(t, "    huff_table(lens, NS, HMAXS, S->ht0);\n    for (x = 0; x <= PLM; x++) {", "    PT(8); huff_table(lens, NS, HMAXS, S->ht0);\n    for (x = 0; x <= PLM; x++) {")
t = rep(t, "    pl_rounds4(t2, t1, dbl, lp, lim, bp, op, oe);", "    PT(9); pl_rounds4(t2, t1, dbl, lp, lim, bp, op, oe);")
t = rep(t, "    /* what is left of each stream: checked. Rounds of five two-symbol lookups while they fit, then one symbol at a time. */\n    for (s = 0; s < PSEG; s++) {\n        uint8_t *p = op[s]; size_t b = bp[s]; const uint8_t *q = lp[s];", "    PT(10);\n    for (s = 0; s < PSEG; s++) {\n        uint8_t *p = op[s]; size_t b = bp[s]; const uint8_t *q = lp[s];")
t = rep(t, "    *used_out = at; return 0;\n}\n/* one block in the planes layout;", "    PT(11); *used_out = at; return 0;\n}\n/* one block in the planes layout;")
t = rep(t, "wr16(T, i, ((b & 1u) << 15) | ((uint32_t)sym[i] << 7) | (b >> 1)); }                /* vectorisable */\n        return 0;", "wr16(T, i, ((b & 1u) << 15) | ((uint32_t)sym[i] << 7) | (b >> 1)); }                /* vectorisable */\n        PT(12); return 0;")
t = rep(t, "        }\n        return 0;\n    }\n}\n#endif", "        }\n        PT(13); return 0;\n    }\n}\n#endif")
names = ["(before)", "enc: take the sample", "enc: choose k and mode", "enc: main pass", "enc: code lengths", "enc: write codes", "", "", "(between)", "dec: build tables", "dec: codes, four-stream rounds", "dec: codes, stream tails", "dec single: rebuild values", "dec delta: raw bits, side list, values", "hash", ""]
m = rep(m, "typedef struct { uint32_t xmax, rcp, bias; uint16_t cmpl, shift; } Enc;", "#include <x86intrin.h>\nstatic unsigned long long pt_acc[16], pt_last; static const char *pt_name[16] = { " + ", ".join('"%s"' % x for x in names) + " };\n#define PT(k) do { unsigned long long now_ = __rdtsc(); pt_acc[k] += now_ - pt_last; pt_last = now_; } while (0)\ntypedef struct { uint32_t xmax, rcp, bias; uint16_t cmpl, shift; } Enc;")
m = rep(m, "size_t len; long long at; uint64_t a64, h64 = hash64(C->tg + off * wb, n * wb); uint32_t l32;", "size_t len; long long at; uint64_t a64, h64; uint32_t l32; PT(7); h64 = hash64(C->tg + off * wb, n * wb); PT(14);")
m = rep(m, "at = C->pos; len = enc_job(C, S, off, n, C->out + at); a64 = (uint64_t)at;", "at = C->pos; len = enc_job(C, S, off, n, C->out + at); PT(7); a64 = (uint64_t)at;")
m = rep(m, "if (dec_job(C, S, blk, l32, off, n)) { ERR_SET(C, 4); break; }", "PT(8); if (dec_job(C, S, blk, l32, off, n)) { ERR_SET(C, 4); break; } PT(8);")
m = rep(m, "if (h64 != hash64(C->back + off * wb, n * wb)) { ERR_SET(C, 5); break; } }", "if (h64 != hash64(C->back + off * wb, n * wb)) { ERR_SET(C, 5); break; } } PT(14);")
m = rep(m, "    fflush(stdout); free(T); free(R); free(out); free(back); fdl4_trim();", "    { int k_; unsigned long long tot_ = 0; double per = (double)n * (reps + 1); for (k_ = 0; k_ < 16; k_++) if (pt_name[k_][0] && pt_name[k_][0] != '(') tot_ += pt_acc[k_]; for (k_ = 0; k_ < 16; k_++) if (pt_acc[k_] && pt_name[k_][0] && pt_name[k_][0] != '(') printf(\"   %-40s %6.2f ticks per value  %4.1f%%\\n\", pt_name[k_], pt_acc[k_] / per, 100.0 * pt_acc[k_] / tot_); }\n    fflush(stdout); free(T); free(R); free(out); free(back); fdl4_trim();")
open(dst + "/fdl4_tpl.h", "w", newline="\n").write(t); open(dst + "/fdl4.c", "w", newline="\n").write(m); print("profiling copy written")
