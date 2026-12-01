p = "C:/tmp/ckpt-pub/payload/module_speed.py"; s = open(p).read()
pairs = (("title, pn, po = sys.argv[1:4]", "title, pn, po = sys.argv[1:4]; LEVEL = int(sys.argv[4]) if len(sys.argv) > 4 else 0; title += ' [profile level %d]' % LEVEL"),
         ("mlcodec._encode_stream(jobs, th, 0)", "mlcodec._encode_stream(jobs, th, LEVEL)"),
         ("prev=old if d else None, threads=th)); g, tl", "prev=old if d else None, threads=th, level=LEVEL)); g, tl"))
for a, b in pairs:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
open(p, "w", newline="\n").write(s)
import ast; ast.parse(s); print("module_speed takes a level")
