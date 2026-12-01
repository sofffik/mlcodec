"""Round 33: the fix for 16-bit-valued float32 works (x1.10-1.15 of 0.2.9), but bfloat16 kept in float32 went from
x0.93-0.95 to x0.89-0.90: the sample now ran the general 16-bit conversion on every sampled value.
  - the general conversion is tried on the sample only when most sampled values already are plain IEEE halves;
  - a block whose first 64 values have zero low halves is tested for that kind at once, before any sampling
    (that is the 0.2.9 path for bfloat16 kept in float32)."""
p = "C:/tmp/mlcodec-pkg/src_c/fdl4.c"; s = open(p, encoding="utf-8").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:80]); s = s.replace(a, b)
rep("    for (b = 0; b + 64 <= n; b += 1024) { for (i = b; i < b + 64; i++) { memcpy(&u, V + 4 * i, 4); z += (u == 0); l += ((u & 0xFFFFu) == 0); h += hok1(u); f += (size_t)(f32_to_f16(u, &t) != 0); } c += 64; }\n"
    "    if (l == c) return 2;                                                   /* every sampled value has a zero low half */\n"
    "    if (h == c) return 3;                                                   /* every sampled value is an exact IEEE half */\n"
    "    if (f == c) return 4;                                                   /* every sampled value is some 16-bit float (subnormals included) */\n",
    "    for (b = 0; b + 64 <= n; b += 1024) { for (i = b; i < b + 64; i++) { memcpy(&u, V + 4 * i, 4); z += (u == 0); l += ((u & 0xFFFFu) == 0); h += hok1(u); } c += 64; }\n"
    "    if (l == c) return 2;                                                   /* every sampled value has a zero low half */\n"
    "    if (h == c) return 3;                                                   /* every sampled value is an exact IEEE half */\n"
    "    if (h * 8 >= c * 7) {                                                   /* nearly all are: are the rest 16-bit floats of the other kinds (subnormals)? */\n"
    "        for (b = 0; b + 64 <= n; b += 1024) for (i = b; i < b + 64; i++) { memcpy(&u, V + 4 * i, 4); f += (size_t)(f32_to_f16(u, &t) != 0); }\n"
    "        if (f == c) return 4;                                               /* every sampled value is some 16-bit float */\n"
    "    }\n")
rep("    int sc = scan32(V, n);\n",
    "    int sc;\n"
    "    if (n >= 64) {                                                          /* zero low halves at the start: most likely the whole block is of that kind */\n"
    "        uint32_t lo = 0; for (i = 0; i < 64; i++) { memcpy(&u, V + 4 * i, 4); lo |= u; }\n"
    "        if (!(lo & 0xFFFFu) && !cv_lowor(V, n)) { cv_hi(V, S->n16t, n); out[0] = 0x81; return 1 + enc_vals16(S, (const uint8_t *)S->n16t, n, out + 1, zdone); }\n"
    "    }\n"
    "    sc = scan32(V, n);\n")
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")
