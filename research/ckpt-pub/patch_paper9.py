p = "C:/tmp/mlcodec-pkg/paper/mlcodec.tex"; s = open(p, encoding="utf-8").read()
a = r"while being 8--20\% smaller."
assert a in s
s = s.replace(a, r"while being 3--21\% smaller.")
open(p, "w", encoding="utf-8", newline="\n").write(s); print("ok")
