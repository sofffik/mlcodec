"""Round 33 payload: 0.2.9, the source of rounds 30-32, and the source with the general 16-bit conversion tried before counting."""
import os, shutil, subprocess
B = "C:/tmp/ckpt-pub/payload_bisect"; P = "C:/tmp/mlcodec-pkg"
shutil.rmtree(B, ignore_errors=True); os.makedirs(B)
def put(name, c, h):
    os.makedirs(B + "/" + name); open(B + "/" + name + "/fdl4.c", "w", encoding="utf-8", newline="\n").write(c); open(B + "/" + name + "/fdl4_tpl.h", "w", encoding="utf-8", newline="\n").write(h)
def rd(p): return open(p, encoding="utf-8").read()
def git(rev, f): return subprocess.run(["git", "-C", P, "show", rev + ":" + f], capture_output=True, check=True).stdout.decode("utf-8")
put("a_029", rd("C:/tmp/mlcodec-pkg-backup-0.2.9/src_c/fdl4.c"), rd("C:/tmp/mlcodec-pkg-backup-0.2.9/src_c/fdl4_tpl.h"))
put("e_round30", git("32609ac", "src_c/fdl4.c"), git("32609ac", "src_c/fdl4_tpl.h"))
put("h_round33", git("2188dbd", "src_c/fdl4.c"), git("2188dbd", "src_c/fdl4_tpl.h"))
put("i_current", rd(P + "/src_c/fdl4.c"), rd(P + "/src_c/fdl4_tpl.h"))
for x in ("prep.py", "mk_bf.py", "mk_small.py", "mk_mixed_s.py", "mk_dict.py"): shutil.copy("C:/tmp/ckpt-pub/payload/" + x, B)
shutil.copy("C:/tmp/ckpt-pub/payload_bisect_bench.py", B + "/bench.py")
print("variants:", sorted(d for d in os.listdir(B) if os.path.isdir(B + "/" + d)))
