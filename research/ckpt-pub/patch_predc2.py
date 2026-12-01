"""The fused kind can create NaNs (inf - inf) and combine two NaN operands; x86 and ARM give such results different
bits. Every NaN the fused kind produces is replaced by one fixed NaN, in the C form and in the NumPy definition."""
R = "C:/tmp/mlcodec-pkg/"
def patch(path, pairs):
    s = open(R + path, encoding="utf-8").read()
    for a, b in pairs:
        assert s.count(a) == 1, (path, s.count(a), a[:80]); s = s.replace(a, b)
    open(R + path, "w", encoding="utf-8", newline="\n").write(s)
patch("src_c/fdl4.c", [
("    const float *restrict r = (const float *)ref; float *restrict o = (float *)out; const float cf = (float)c; size_t i, b, m; int s;\n    if (kind < 0 || kind > 2 || steps < 1 || (n && (!ref || !out))) return 1;\n",
 "    const float *restrict r = (const float *)ref; float *restrict o = (float *)out; const float cf = (float)c; size_t i, b, m; int s;\n    const uint32_t qn = 0x7FC00000u; float canon;\n    if (kind < 0 || kind > 2 || steps < 1 || (n && (!ref || !out))) return 1;\n    memcpy(&canon, &qn, 4);\n"),
("            for (s = 1; s < steps; s++) for (i = 0; i < m; i++) o[b + i] = (float)((double)o[b + i] - c * (double)o[b + i]);\n        }\n",
 "            for (s = 1; s < steps; s++) for (i = 0; i < m; i++) o[b + i] = (float)((double)o[b + i] - c * (double)o[b + i]);\n            for (i = 0; i < m; i++) o[b + i] = o[b + i] != o[b + i] ? canon : o[b + i];   /* one NaN for all machines */\n        }\n"),
("   kind 2: `steps` times x = (float)((double)x - c * (double)x); for a c that is a float value the product is exact in\n           double, so the result does not depend on whether the compiler fuses the two operations\n",
 "   kind 2: `steps` times x = (float)((double)x - c * (double)x); for a c that is a float value the product is exact in\n           double, so the result does not depend on whether the compiler fuses the two operations; a NaN result\n           (inf - inf, or a NaN going in) is stored as the one NaN 0x7FC00000, since machines differ in the bits they give\n"),
])
patch("mlcodec/torch_ckpt.py", [
("            out[i:i + chunk] = y\n    if \"floor\" in pred:                                # the rule is max(decayed value, floor)\n",
 "            out[i:i + chunk] = y\n    if kind == \"fma\":                                   # one NaN for all machines (x86 and ARM differ in the bits of inf - inf)\n        bad = np.isnan(out)\n        if bad.any():\n            out.view(np.uint32)[bad] = 0x7FC00000\n    if \"floor\" in pred:                                # the rule is max(decayed value, floor)\n"),
])
print("patched")
