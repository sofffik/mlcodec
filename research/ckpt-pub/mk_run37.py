s = open("C:/tmp/ckpt-pub/run30.sh", encoding="utf-8").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:70]); s = s.replace(a, b)
rep("# round 30: low halves from a dictionary (mixed-width wrapper, kind 4): hashes, sanitizers, speed, and fine-tuned weights alone against ZipNN.",
    "# round 37: unchanged values marked in blocks coded against a reference (block mode 11); the fast profile stays fast on small differences.\n# Hashes, sanitizers, speed against 0.2.9, package tests, real fine-tunes again in both profiles. Based on round 30:")
rep("$PY mk_dict.py g32t.bin gh32.bin gd_ 1200003 > /dev/null\n", "$PY mk_dict.py g32t.bin gh32.bin gd_ 1200003 > /dev/null\n$PY mk_same.py g16r.bin 16 gs16_ > /dev/null; $PY mk_same.py g32r.bin 32 gs32_ > /dev/null\n")
SAME = ''.join(' "%d gs%d_%s.bin gs%d_ref.bin"' % (w, w, k, w) for w in (16, 32) for k in ("same", "one", "c2", "c30", "c60", "rows"))
DICT = ' "32 gd_decay.bin -" "32 gd_decayall.bin -" "32 gd_five.bin -" "32 gd_many.bin -" "32 gd_int8.bin -" "32 gd_dz.bin -"'
rep(DICT + '; do ./fdl4_self', DICT + SAME + '; do ./fdl4_self')
rep(DICT + '; do for th in 1 4; do', DICT + SAME + '; do for th in 1 4; do')
rep("  $PY mk_dict.py b32t.bin gh32.bin bd_ 5000010 > /dev/null\n", "  $PY mk_dict.py b32t.bin gh32.bin bd_ 5000010 > /dev/null\n  $PY mk_same.py b16r.bin 16 bs16_ > /dev/null; $PY mk_same.py b32r.bin 32 bs32_ > /dev/null   # five blocks, for the thread sanitizer\n")
rep('"32 bd_decay.bin -" "32 bd_five.bin -" "32 bd_dz.bin -" "32 bd_int8.bin -"; do', '"32 bd_decay.bin -" "32 bd_five.bin -" "32 bd_dz.bin -" "32 bd_int8.bin -" "16 bs16_same.bin bs16_ref.bin" "16 bs16_c2.bin bs16_ref.bin" "16 bs16_c30.bin bs16_ref.bin" "16 bs16_rows.bin bs16_ref.bin" "32 bs32_same.bin bs32_ref.bin" "32 bs32_c30.bin bs32_ref.bin" "32 bs32_rows.bin bs32_ref.bin"; do')
# edge sizes with a reference
rep('  echo "edge sizes (1 .. 70001 values; all zeros, one non-zero, minus zeros, mixed): $ERUNS sanitizer runs, $EFAIL failed"\n',
    '  echo "edge sizes (1 .. 70001 values; all zeros, one non-zero, minus zeros, mixed): $ERUNS sanitizer runs, $EFAIL failed"\n'
    '  RFAIL=0; RRUNS=0\n'
    '  for n in 1 7 8 9 255 256 257 1000 16383 16385 70001; do for w in 16 32; do $PY mk_same.py g${w}r.bin $w er_ $n > /dev/null; for k in same one c2 c30 c60 rows; do for lv in 0 1; do\n'
    '    ./fdl4_san $w er_$k.bin er_ref.bin 1 0 $lv 60 > san.out 2> san.err; rc=$?; RRUNS=$((RRUNS+1))\n'
    '    if [ $rc -ne 0 ] || ! grep -aq "BIT-EXACT" san.out || ! grep -aq " 0 SILENTLY WRONG" san.out; then RFAIL=$((RFAIL+1)); echo "  FAILED $w bits, $n values, $k, level $lv [exit $rc]"; grep -a "ERROR\\|SUMMARY\\|runtime error" san.err | head -3; fi; done; done; done; done\n'
    '  echo "edge sizes against a reference (1 .. 70001 values; same, one changed, 2% / 30% / 60% changed, rows): $RRUNS sanitizer runs, $RFAIL failed"\n')
rep('"float32, 43% of rows 16-bit-origin after weight decay|32|rd_decay.bin|-|float32"', '"float16 equal to its reference|16|xs_same.bin|xs_ref.bin|float16" "float16, 2% of the values changed|16|xs_c2.bin|xs_ref.bin|float16" "float16, 30% changed|16|xs_c30.bin|xs_ref.bin|float16" "float16, 60% changed|16|xs_c60.bin|xs_ref.bin|float16" "float16, 30% of the rows changed|16|xs_rows.bin|xs_ref.bin|float16" "float32 (16-bit-valued), 30% changed|32|ys_c30.bin|ys_ref.bin|float32" "float32, 43% of rows 16-bit-origin after weight decay|32|rd_decay.bin|-|float32"')
rep("  $PY mk_dict.py o32.bin x_t32.bin rd_ 30000003               # real weights again: 16-bit-origin rows after 1100 steps of weight decay\n",
    "  $PY mk_dict.py o32.bin x_t32.bin rd_ 30000003               # real weights again: 16-bit-origin rows after 1100 steps of weight decay\n  $PY mk_same.py x_r16.bin 16 xs_; $PY mk_same.py x_r32.bin 32 ys_ > /dev/null   # real Pythia weights as the reference\n")
rep("  rm -f x_*.bin b*.bin rm_*.bin rd_*.bin o32.bin e_*.bin\n", "  rm -f x_*.bin b*.bin rm_*.bin rd_*.bin o32.bin e_*.bin xs_*.bin ys_*.bin er_*.bin\n")
rep("for t in test_roundtrip test_robustness test_streaming test_torch_ckpt test_integrations test_hooks test_checkpoint_parts; do", "for t in test_roundtrip test_robustness test_streaming test_torch_ckpt test_integrations test_hooks test_checkpoint_parts test_reference_blocks; do")
a = s.index('  echo "######## real Adam checkpoints ########"'); b = s.index('echo "ALL DONE"')
s = s[:a] + '  echo "######## real fine-tunes against their bases, both profiles ########"\n  mkdir -p ../work && cd ../work && $PY ../ft_density.py 2>&1 | grep -av "Warning\\|warn("\nfi\n' + s[b:]
open("C:/tmp/ckpt-pub/run37.sh", "w", encoding="utf-8", newline="\n").write(s)
print("run37.sh written")
