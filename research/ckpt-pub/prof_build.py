"""Make a profiling copy of the codec: cycle counters around the phases of the 16-bit planes coder. usage: prof_build.py srcdir dstdir"""
import sys, os, shutil
src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
t = open(src + "/fdl4_tpl.h", newline="").read().replace("\r\n", "\n"); m = open(src + "/fdl4.c", newline="").read().replace("\r\n", "\n")
def ins(s, anchor, code, after=False):
    assert s.count(anchor) == 1, (s.count(anchor), anchor[:70])
    return s.replace(anchor, anchor + code if after else code + anchor)
# encoder
t = ins(t, "        for (i = 0; i < n; i++) {                                               /* vectorisable: difference and class of every value */", "        PT(0);\n")
t = ins(t, "        memset(sumL, 0, sizeof(sumL)); memset(cnt, 0, sizeof(cnt));", "        PT(1);\n")
t = ins(t, "    for (c = 0; c < 4; c++) memset(hs[c][0], 0, sizeof(hs[c][0]));", "    PT(2);\n")
t = ins(t, "    for (c = 0; c < NS; c++) { h[c] = hs[0][0][c] + hs[1][0][c] + hs[2][0][c] + hs[3][0][c]; used += h[c] != 0; }", "    PT(3);\n")
t = ins(t, "    out[o++] = delta ? 8 : 7;", "    PT(4);\n")
t = ins(t, "    if (delta) { uint32_t rl = (uint32_t)rawlen;", "    PT(5);\n")
t = ins(t, "    memset(out + o, 0, 8);\n    return o;\n}\nstatic int dec_planes16", "    PT(6);\n")
# decoder
t = ins(t, "    size_t i, o = 0, used; uint8_t *restrict sym = S->sym;\n    if (mode == 7) {", "\n    PT(8);", after=True) if False else t
t = t.replace("        if (pl_get_codes(S, in, blen, &used, sym, n)) return 1;\n        o = used; if (blen - o < n) return 1;", "        PT(8); if (pl_get_codes(S, in, blen, &used, sym, n)) return 1; PT(9);\n        o = used; if (blen - o < n) return 1;")
t = t.replace("        return 0;\n    }\n    {\n        uint32_t *restrict z32 = (uint32_t *)S->tmp, km[256]", "        PT(10);\n        return 0;\n    }\n    {\n        uint32_t *restrict z32 = (uint32_t *)S->tmp, km[256]")
t = t.replace("        if (pl_get_codes(S, in + o, blen - o, &used, sym, n)) return 1;\n        o += used; if (blen - o < 4) return 1;", "        PT(8); if (pl_get_codes(S, in + o, blen - o, &used, sym, n)) return 1; PT(9);\n        o += used; if (blen - o < 4) return 1;")
t = ins(t, "        if (ne) { const uint8_t *p = sym, *pe = sym + n;", "        PT(11);\n")
t = ins(t, "        for (i = 0; i < n; i++) { uint32_t z = z32[i], r = rd16(R, i); uint32_t d = (z >> 1) ^ (0u - (z & 1));", "        PT(12);\n")
t = t.replace("wr16(T, i, pl_unord((uint32_t)pl_ord(r) + d)); }    /* vectorisable */\n        return 0;", "wr16(T, i, pl_unord((uint32_t)pl_ord(r) + d)); }    /* vectorisable */\n        PT(13);\n        return 0;")
# timers
m = ins(m, "typedef struct { uint32_t xmax, rcp, bias; uint16_t cmpl, shift; } Enc;", "#include <x86intrin.h>\nstatic unsigned long long pt_acc[16], pt_last; static const char *pt_name[16] = { \"(before)\", \"enc: differences and classes\", \"enc: sample, choose k and mode\", \"enc: main pass (coded byte, raw bits, histogram)\", \"enc: code lengths\", \"enc: write codes\", \"enc: copy raw plane\", \"\", \"(between)\", \"dec: read codes\", \"dec single: rebuild values\", \"dec delta: raw bits to z\", \"dec delta: side list\", \"dec delta: z to values\", \"hash\", \"copy block to output\" };\n#define PT(k) do { unsigned long long now_ = __rdtsc(); pt_acc[k] += now_ - pt_last; pt_last = now_; } while (0)\n")
m = m.replace("size_t len = enc_job(C, S, off, n, buf); long long at; uint64_t a64, h64 = hash64(C->tg + off * wb, n * wb);", "size_t len; long long at; uint64_t a64, h64; PT(7); len = enc_job(C, S, off, n, buf); PT(7); h64 = hash64(C->tg + off * wb, n * wb); PT(14);")
m = m.replace("memcpy(C->out + at, buf, len); memcpy(C->index + j * IDX1, &a64, 8);", "memcpy(C->out + at, buf, len); PT(15); memcpy(C->index + j * IDX1, &a64, 8);")
m = m.replace("if (dec_job(C, S, blk, l32, off, n)) { ERR_SET(C, 4); break; }", "PT(8); if (dec_job(C, S, blk, l32, off, n)) { ERR_SET(C, 4); break; } PT(8);")
m = m.replace("if (h64 != hash64(C->back + off * wb, n * wb)) { ERR_SET(C, 5); break; } }", "if (h64 != hash64(C->back + off * wb, n * wb)) { ERR_SET(C, 5); break; } } PT(14);")
m = m.replace("    fflush(stdout); free(T); free(R); free(out); free(back); fdl4_trim();", "    { int k_; unsigned long long tot_ = 0; double per = (double)n * (reps + 1); for (k_ = 0; k_ < 16; k_++) if (k_ != 0 && k_ != 7 && k_ != 8) tot_ += pt_acc[k_]; for (k_ = 0; k_ < 16; k_++) if (pt_acc[k_] && pt_name[k_][0] && pt_name[k_][0] != '(') printf(\"   %-52s %6.2f ticks per value  %4.1f%%\\n\", pt_name[k_], pt_acc[k_] / per, 100.0 * pt_acc[k_] / tot_); }\n    fflush(stdout); free(T); free(R); free(out); free(back); fdl4_trim();")
assert m.count("PT(") >= 7 and t.count("PT(") >= 12, (m.count("PT("), t.count("PT("))
open(dst + "/fdl4_tpl.h", "w", newline="\n").write(t); open(dst + "/fdl4.c", "w", newline="\n").write(m); print("profiling copy written:", t.count("PT("), "+", m.count("PT("), "probes")
