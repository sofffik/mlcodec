"""Round 28: 16-bit-valued float32 single encode was 0.87 of 0.2.9, because an all-narrow block now paid for the
three-counter pass before being narrowed. When the sample is all of one narrow kind, try the cheap whole-block check
first (the same one 0.2.9 used) and narrow at once."""
p = "C:/tmp/mlcodec-pkg/src_c/fdl4.c"; s = open(p, encoding="utf-8").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:70]); s = s.replace(a, b)
rep("    return l == c || h == c || z * 96 >= c || (l >= h ? l : h) * 52 >= c;\n}",
    "    if (l == c) return 2;                                                   /* every sampled value has a zero low half */\n    if (h == c) return 3;                                                   /* every sampled value is an exact IEEE half */\n    return z * 96 >= c || (l >= h ? l : h) * 52 >= c;\n}")
rep("    if (scan32(V, n)) for (i = 0; i < n; i++) { memcpy(&u, V + 4 * i, 4); z += (u == 0); l += ((u & 0xFFFFu) == 0); h += hok1(u); }\n",
    "    int sc = scan32(V, n);\n"
    "    if (sc == 2 && !cv_lowor(V, n)) { cv_hi(V, S->n16t, n); out[0] = 0x81; return 1 + enc_vals16(S, (const uint8_t *)S->n16t, n, out + 1, zdone); }\n"
    "    if (sc == 3 && !cv_bad(V, n)) { cv_hcv(V, S->n16t, n); out[0] = 0x83; return 1 + enc_vals16(S, (const uint8_t *)S->n16t, n, out + 1, zdone); }\n"
    "    if (sc) for (i = 0; i < n; i++) { memcpy(&u, V + 4 * i, 4); z += (u == 0); l += ((u & 0xFFFFu) == 0); h += hok1(u); }\n")
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")
