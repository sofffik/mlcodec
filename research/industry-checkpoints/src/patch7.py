"""stop the compiler from auto-vectorising the bit-serial loops (it produced slow code for the 16-bit decoder)"""
D = "C:/tmp/industry/checkpoints/src/"
for fn in ("fd4_tpl.bak",):
    s = open(D + fn).read()
    a = "        size_t bp = 0;\n        for (i = 0; i < n; i++) {\n            uint32_t r = FN(rd)(R, i); unsigned L = sym[i]"
    assert a in s
    s = s.replace(a, "        size_t bp = 0;\n#pragma clang loop vectorize(disable) interleave(disable)\n        for (i = 0; i < n; i++) {\n            uint32_t r = FN(rd)(R, i); unsigned L = sym[i]")
    b = "        for (i = 0; i < n; i++) {\n            uint32_t t = FN(rd)(T, i), r = FN(rd)(R, i); int64_t d ="
    assert b in s
    s = s.replace(b, "#pragma clang loop vectorize(disable) interleave(disable)\n" + b)
    open(D + fn, "w").write(s)
print("ok")
