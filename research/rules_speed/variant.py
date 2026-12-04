"""Makes a variant of fdlr.c for an experiment. usage: variant.py <in.c> <out.c> <name>
novec: the apply loops with clang loop vectorization disabled."""
import sys

src, dst, name = sys.argv[1:4]
s = open(src, encoding="utf-8").read()
BS = chr(92)
if name == "novec":
    old = "#define APPLY_LOOP(W, FORM, LEV) " + BS + "\n    for (size_t i = 0; i < n; i++) { " + BS + "\n"
    assert s.count(old) == 1, "anchor"
    s = s.replace(old, "#define APPLY_LOOP(W, FORM, LEV) " + BS + "\n    _Pragma(\"clang loop vectorize(disable)\") for (size_t i = 0; i < n; i++) { " + BS + "\n")
else:
    sys.exit("unknown variant " + name)
open(dst, "w", encoding="utf-8", newline="\n").write(s)
print("variant", name, "->", dst)
