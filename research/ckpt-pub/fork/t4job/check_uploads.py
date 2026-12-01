"""Static check: every file the remote chain reads must be in collect.py's upload list (CODE).
Caught after the fact on 2026-11-30: ours_gen.py reads place_t4.py, which was never uploaded."""
import ast, os, re, sys
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, sys.argv[1] if len(sys.argv) > 1 else "collect.py"), encoding="utf-8").read()
code = set(ast.literal_eval(re.search(r"^CODE = (\(.*?\))", src, re.M).group(1)))
need = {}
sh = open(os.path.join(here, sys.argv[2] if len(sys.argv) > 2 else "all.sh"), encoding="utf-8").read()
for f in re.findall(r"/content/([\w.-]+\.(?:py|sh|tar\.gz))\b", sh): need.setdefault(f, "all.sh")
for f in sorted(code):
    if f.endswith(".py") and os.path.exists(os.path.join(here, f)):
        for lit in re.findall(r"[\"']([\w.-]+\.py)[\"']", open(os.path.join(here, f), encoding="utf-8").read()):
            if os.path.exists(os.path.join(here, lit)): need.setdefault(lit, f)
missing = {f: by for f, by in need.items() if f not in code}
absent = [f for f in code if not os.path.exists(os.path.join(here, f))]
if missing or absent:
    print("UPLOAD CHECK FAILED: read but not uploaded %s; in CODE but not on disk %s" % (missing, absent)); sys.exit(1)
print("upload check OK: %d files needed, all in CODE" % len(need))
