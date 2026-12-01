s = open("C:/tmp/ckpt-pub/run29.sh", encoding="utf-8").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:70]); s = s.replace(a, b)
rep("# round 29: narrow blocks take the cheap whole-block check first; share of optimizer state a step leaves untouched.",
    "# round 30: low halves from a dictionary (mixed-width wrapper, kind 4): hashes, sanitizers, speed, and fine-tuned weights alone against ZipNN.\n# Otherwise round 29: narrow blocks take the cheap whole-block check first; share of optimizer state a step leaves untouched.")
rep("$PY mk_mixed_s.py g32t.bin gh32.bin gm_ 1200003 > /dev/null\n", "$PY mk_mixed_s.py g32t.bin gh32.bin gm_ 1200003 > /dev/null\n$PY mk_dict.py g32t.bin gh32.bin gd_ 1200003 > /dev/null\n")
DICT = ' "32 gd_decay.bin -" "32 gd_decayall.bin -" "32 gd_five.bin -" "32 gd_many.bin -" "32 gd_int8.bin -" "32 gd_dz.bin -"'
rep('"32 gm_zh32.bin gm_r32.bin" "16 gm_z16.bin gm_r16.bin"; do ./fdl4_self', '"32 gm_zh32.bin gm_r32.bin" "16 gm_z16.bin gm_r16.bin"' + DICT + '; do ./fdl4_self')
rep('"32 grnd.bin -" "16 grnd.bin -"; do for th in 1 4; do', '"32 grnd.bin -" "16 grnd.bin -"' + DICT + '; do for th in 1 4; do')
rep("  $PY mk_mixed_s.py b32t.bin gh32.bin bm_ 5000010 > /dev/null # five blocks, for the thread sanitizer\n",
    "  $PY mk_mixed_s.py b32t.bin gh32.bin bm_ 5000010 > /dev/null # five blocks, for the thread sanitizer\n"
    "  $PY mk_dict.py o32.bin x_t32.bin rd_ 30000003               # real weights again: 16-bit-origin rows after 1100 steps of weight decay\n"
    "  $PY mk_dict.py b32t.bin gh32.bin bd_ 5000010 > /dev/null\n")
rep("    m = f.copy(); m[::2] = -0.0; m.tofile('e_m%d.bin' % n)\"\n",
    "    m = f.copy(); m[::2] = -0.0; m.tofile('e_m%d.bin' % n)\nfor name in ('decay', 'five', 'int8', 'dz'):\n    a = np.fromfile('gd_' + name + '.bin', np.uint32)\n    for n in (255, 256, 257, 300, 1000, 16383, 16385): a[:n].tofile('e_d%s%d.bin' % (name, n))\"\n")
rep('"32 bm_zh32.bin bm_r32.bin" "32 b32t.bin b32r.bin" "16 b16t.bin b16r.bin"; do', '"32 bm_zh32.bin bm_r32.bin" "32 b32t.bin b32r.bin" "16 b16t.bin b16r.bin" "32 bd_decay.bin -" "32 bd_five.bin -" "32 bd_dz.bin -" "32 bd_int8.bin -"; do')
rep('"float32, 31% zero rows, 120 MB|32|rm_z32.bin|-|float32"', '"float32, 43% of rows 16-bit-origin after weight decay|32|rd_decay.bin|-|float32" "float32, every value of that kind|32|rd_decayall.bin|-|float32" "float32, 8-bit weights times a scale|32|rd_int8.bin|-|float32" "float32, 31% zero rows, 120 MB|32|rm_z32.bin|-|float32"')
rep("  rm -f x_*.bin b*.bin rm_*.bin o32.bin e_*.bin\n", "  rm -f x_*.bin b*.bin rm_*.bin rd_*.bin o32.bin e_*.bin\n")
open("C:/tmp/ckpt-pub/run30.sh", "w", encoding="utf-8", newline="\n").write(s)
print("run30.sh written;", s.count("edge sizes"), "edge line(s)")
