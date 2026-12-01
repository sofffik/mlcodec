p = "C:/tmp/ckpt-pub/payload/paper_bench.py"; s = open(p, encoding="utf-8").read()
bad = 'print("\n######## weights alone, float32 (no reference) ########", flush=True)'
assert bad in s, "pattern not found"
s = s.replace(bad, 'print("\\n######## weights alone, float32 (no reference) ########", flush=True)')
import ast; ast.parse(s)
open(p, "w", encoding="utf-8", newline="\n").write(s); print("fixed")
