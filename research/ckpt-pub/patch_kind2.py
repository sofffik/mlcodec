"""Round 31: single encode of 16-bit-valued float32 (Pythia-70m) is 12-15% slower than 0.2.9. Cause, measured: every
block of that file holds a few subnormal halves (0.27% of the values), so it is narrowed by the general conversion
(block kind 2), not by the plain IEEE-half test (kind 3). On that path the wrapper code ran its three-counter pass over
the block first. Now: when every sampled value converts to a 16-bit float, try the conversion before counting."""
p = "C:/tmp/mlcodec-pkg/src_c/fdl4.c"; s = open(p, encoding="utf-8").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:80]); s = s.replace(a, b)
rep("    size_t z = 0, l = 0, h = 0, c = 0, b, i; uint32_t u;\n    if (n < SCAN_MIN) return 1;\n    for (b = 0; b + 64 <= n; b += 1024) { for (i = b; i < b + 64; i++) { memcpy(&u, V + 4 * i, 4); z += (u == 0); l += ((u & 0xFFFFu) == 0); h += hok1(u); } c += 64; }\n",
    "    size_t z = 0, l = 0, h = 0, f = 0, c = 0, b, i; uint32_t u; uint16_t t;\n    if (n < SCAN_MIN) return 1;\n    for (b = 0; b + 64 <= n; b += 1024) { for (i = b; i < b + 64; i++) { memcpy(&u, V + 4 * i, 4); z += (u == 0); l += ((u & 0xFFFFu) == 0); h += hok1(u); f += (size_t)(f32_to_f16(u, &t) != 0); } c += 64; }\n")
rep("    if (h == c) return 3;                                                   /* every sampled value is an exact IEEE half */\n",
    "    if (h == c) return 3;                                                   /* every sampled value is an exact IEEE half */\n"
    "    if (f == c) return 4;                                                   /* every sampled value is some 16-bit float (subnormals included) */\n")
rep("    if (sc) for (i = 0; i < n; i++) { memcpy(&u, V + 4 * i, 4); z += (u == 0); l += ((u & 0xFFFFu) == 0); h += hok1(u); }\n",
    "    if (sc == 4) {                                                          /* the general conversion first: it stops at the first value that does not fit */\n"
    "        for (i = 0; i < n; i++) { memcpy(&u, V + 4 * i, 4); if (!f32_to_f16(u, &S->n16t[i])) break; }\n"
    "        if (i == n) { out[0] = 0x82; return 1 + enc_vals16(S, (const uint8_t *)S->n16t, n, out + 1, zdone); }\n"
    "    }\n"
    "    if (sc) for (i = 0; i < n; i++) { memcpy(&u, V + 4 * i, 4); z += (u == 0); l += ((u & 0xFFFFu) == 0); h += hok1(u); }\n")
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")
