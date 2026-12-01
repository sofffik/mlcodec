"""Round 31 payload: source variants along the history, to find where single encode of 16-bit-valued float32 lost 12-15%."""
import os, shutil, subprocess
B = "C:/tmp/ckpt-pub/payload_bisect"; P = "C:/tmp/mlcodec-pkg"
shutil.rmtree(B, ignore_errors=True); os.makedirs(B)
def put(name, c, h):
    os.makedirs(B + "/" + name); open(B + "/" + name + "/fdl4.c", "w", encoding="utf-8", newline="\n").write(c); open(B + "/" + name + "/fdl4_tpl.h", "w", encoding="utf-8", newline="\n").write(h)
def rd(p): return open(p, encoding="utf-8").read()
def git(rev, f): return subprocess.run(["git", "-C", P, "show", rev + ":" + f], capture_output=True, check=True).stdout.decode("utf-8")
put("a_029", rd("C:/tmp/mlcodec-pkg-backup-0.2.9/src_c/fdl4.c"), rd("C:/tmp/mlcodec-pkg-backup-0.2.9/src_c/fdl4_tpl.h"))
put("b_cpu_dispatch", rd("C:/tmp/mlcodec-pkg-backup-pre-mixed/fdl4.c"), rd("C:/tmp/mlcodec-pkg-backup-pre-mixed/fdl4_tpl.h"))
put("c_first_wrappers", git("840df3b", "src_c/fdl4.c"), git("840df3b", "src_c/fdl4_tpl.h"))
put("d_sample_scan", git("6b16d19", "src_c/fdl4.c"), git("6b16d19", "src_c/fdl4_tpl.h"))
cur, tpl = rd(P + "/src_c/fdl4.c"), rd(P + "/src_c/fdl4_tpl.h")
put("e_current", cur, tpl)
# f: current, but a narrowed block goes straight to the 16-bit block coder, as in 0.2.9 (no enc_vals16 in between)
a1 = "    if (sc == 2 && !cv_lowor(V, n)) { cv_hi(V, S->n16t, n); out[0] = 0x81; return 1 + enc_vals16(S, (const uint8_t *)S->n16t, n, out + 1, zdone); }\n"
a2 = "    if (sc == 3 && !cv_bad(V, n)) { cv_hcv(V, S->n16t, n); out[0] = 0x83; return 1 + enc_vals16(S, (const uint8_t *)S->n16t, n, out + 1, zdone); }\n"
assert cur.count(a1) == 1 and cur.count(a2) == 1
f = cur.replace(a1, a1.replace("enc_vals16(S, (const uint8_t *)S->n16t, n, out + 1, zdone)", "enc_block16(S, (const uint8_t *)S->n16t, NULL, n, out + 1)")).replace(a2, a2.replace("enc_vals16(S, (const uint8_t *)S->n16t, n, out + 1, zdone)", "enc_block16(S, (const uint8_t *)S->n16t, NULL, n, out + 1)"))
put("f_direct_block16", f, tpl)
# g: current, but the 0.2.9 test comes first in enc_coded, so enc_vals32 is never entered for a narrow block
a3 = "    if (!C->rf) return C->W == 16 ? enc_vals16(S, C->tg + off * 2, n, out, 0) : enc_vals32(S, C->tg + off * 4, n, out, 0);\n"
assert cur.count(a3) == 1
g = cur.replace(a3, "    if (!C->rf && C->W == 32) {\n        const uint8_t *T0 = C->tg + off * 4;\n        if (!cv_lowor(T0, n)) { cv_hi(T0, S->n16t, n); out[0] = 0x81; return 1 + enc_block16(S, (const uint8_t *)S->n16t, NULL, n, out + 1); }\n        if (!cv_bad(T0, n)) { cv_hcv(T0, S->n16t, n); out[0] = 0x83; return 1 + enc_block16(S, (const uint8_t *)S->n16t, NULL, n, out + 1); }\n    }\n" + a3)
put("g_old_test_first", g, tpl)
for x in ("prep.py", "mk_bf.py"): shutil.copy("C:/tmp/ckpt-pub/payload/" + x, B)
print("variants:", sorted(d for d in os.listdir(B) if os.path.isdir(B + "/" + d)))
