#!/usr/bin/env bash
# round 45: final source of the day (mode 13 + small-step byte code limited to two bits in the fast profile).
# round 42 was: block mode 13 (wider compact DELTA symbol) verified like round 40.
# round 40 was: small steps as bytes for whole blocks too, and in the compact profile (smallest of the forms kept).
# round 39 was: round 37 again after its fixes: the wrapper needs half of the values unchanged; small steps coded as bytes (inner mode 12); ref_cast in the package.
# round 37 was: unchanged values marked in blocks coded against a reference (block mode 11); the fast profile stays fast on small differences.
# Hashes, sanitizers, speed against 0.2.9, package tests, real fine-tunes again in both profiles. Based on round 30:
# Otherwise round 29: narrow blocks take the cheap whole-block check first; share of optimizer state a step leaves untouched.
# Otherwise round 28 again: round 27 again after the speed pass on the wrappers (sample before counting, groups of eight) and with
# exact replay of optimizer steps in the checkpoint writer; byte-plane analysis of fine-tuned weights.
# Hashes on every system, sanitizers on the new paths, speed against 0.2.9 and ZipNN, real Adam checkpoints, package tests.
cd "$(dirname "$0")"
PY=python3; command -v python3 > /dev/null 2>&1 || PY=python
echo "system: $(uname -s) $(uname -m); $($PY --version 2>&1)"
$PY -m pip install --quiet numpy > /dev/null 2>&1
CC=""; for c in clang gcc cc; do if command -v $c > /dev/null 2>&1; then CC=$c; break; fi; done
$PY mk_small.py > /dev/null
$PY -c "import numpy as np; np.fromfile('g16t.bin', np.float16).astype(np.float32).tofile('gh32.bin')"
$PY mk_mixed_s.py g32t.bin gh32.bin gm_ 1200003 > /dev/null
$PY mk_dict.py g32t.bin gh32.bin gd_ 1200003 > /dev/null
$PY mk_same.py g16r.bin 16 gs16_ > /dev/null; $PY mk_same.py g32r.bin 32 gs32_ > /dev/null
echo "######## self-test: coded-bytes hash per case (must be the same on every system), 200 damaged inputs each ########"
if $CC -O3 -pthread -DFDL4_MAIN -o fdl4_self new/fdl4.c 2> cc_self.log; then
  for lv in 0 1; do for a in "32 g32t.bin g32r.bin" "16 g16t.bin g16r.bin" "16 g16t.bin -" "32 grnd.bin -" "32 gm_z32.bin -" "32 gm_h32.bin -" "32 gm_zh32.bin -" "32 gm_s32.bin -" "16 gm_z16.bin -" "32 gm_zh32.bin gm_r32.bin" "16 gm_z16.bin gm_r16.bin" "32 gd_decay.bin -" "32 gd_decayall.bin -" "32 gd_five.bin -" "32 gd_many.bin -" "32 gd_int8.bin -" "32 gd_dz.bin -" "16 gs16_same.bin gs16_ref.bin" "16 gs16_one.bin gs16_ref.bin" "16 gs16_c2.bin gs16_ref.bin" "16 gs16_c30.bin gs16_ref.bin" "16 gs16_c60.bin gs16_ref.bin" "16 gs16_rows.bin gs16_ref.bin" "32 gs32_same.bin gs32_ref.bin" "32 gs32_one.bin gs32_ref.bin" "32 gs32_c2.bin gs32_ref.bin" "32 gs32_c30.bin gs32_ref.bin" "32 gs32_c60.bin gs32_ref.bin" "32 gs32_rows.bin gs32_ref.bin"; do ./fdl4_self $a 2 0 $lv 200 > s.out 2>&1; rc=$?
    echo "  level $lv $a: $(grep -a 'BIT-EXACT\|FAILED\|MISMATCH' s.out | sed 's/.*pct=\([0-9.]*\).*code_hash=\([0-9a-f]*\).*\(BIT-EXACT\)/\1% \2 \3/' | head -1) | $(grep -a 'damaged-input' s.out | sed 's/.*trials, //') [exit $rc]"; done; done
else echo "  SELF-TEST BUILD FAILED"; head -5 cc_self.log; fi
if [ "$(uname -s)" = "Linux" ]; then
  NP=$(nproc); echo "machine: $NP threads; $(lscpu | grep -m1 'Model name' | sed 's/.*: *//'); $(clang --version 2>/dev/null | head -1)"
  clang -O3 -pthread -DFDL4_MAIN -o fdl4_prev prev/fdl4.c || echo "COMPILE FAILED prev"
  clang -O3 -pthread -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -DFDL4_MAIN -o fdl4_new new/fdl4.c 2> cc_new.log || echo "COMPILE FAILED new"
  echo "compiler warnings for the new source: $(grep -c warning cc_new.log)"; grep warning cc_new.log | head -4
  clang -O1 -g -pthread -fsanitize=address,undefined -fno-sanitize-recover=all -DFDL4_MAIN -o fdl4_san new/fdl4.c || echo "COMPILE FAILED sanitizer build"
  clang -O1 -g -pthread -fsanitize=thread -DFDL4_MAIN -o fdl4_tsan new/fdl4.c || echo "COMPILE FAILED thread sanitizer build"
  for s in 100000 101000; do curl -sL --fail -o p$s.st "https://huggingface.co/EleutherAI/pythia-70m/resolve/step$s/model.safetensors" || echo "DOWNLOAD FAILED $s"; done
  $PY prep.py p100000.st p101000.st x 1 > /dev/null; rm -f p*.st
  $PY mk_bf.py > /dev/null; $PY mk_big.py
  curl -sL --fail -r 0-440000000 -o olmo_part.st "https://huggingface.co/allenai/OLMo-2-1124-7B/resolve/stage1-step928000-tokens3893B/model-00003-of-00006.safetensors" || echo "DOWNLOAD FAILED olmo"
  $PY -c "
import struct
f = open('olmo_part.st', 'rb'); n = struct.unpack('<Q', f.read(8))[0]; f.seek(8 + n); open('o32.bin', 'wb').write(f.read(400000000))"
  rm -f olmo_part.st
  $PY mk_mixed_s.py o32.bin x_t32.bin rm_ 30000003            # real weights: true float32 (OLMo-2 7B) mixed with 16-bit-valued float32 (Pythia-70m)
  $PY mk_mixed_s.py b32t.bin gh32.bin bm_ 5000010 > /dev/null # five blocks, for the thread sanitizer
  $PY mk_dict.py o32.bin x_t32.bin rd_ 30000003               # real weights again: 16-bit-origin rows after 1100 steps of weight decay
  $PY mk_same.py x_r16.bin 16 xs_; $PY mk_same.py x_r32.bin 32 ys_ > /dev/null   # real Pythia weights as the reference
  $PY mk_dict.py b32t.bin gh32.bin bd_ 5000010 > /dev/null
  $PY mk_same.py b16r.bin 16 bs16_ > /dev/null; $PY mk_same.py b32r.bin 32 bs32_ > /dev/null   # five blocks, for the thread sanitizer
  SANFAIL=0; SANRUNS=0; WRONG=0
  for lv in 0 1; do for a in "32 gm_z32.bin -" "32 gm_h32.bin -" "32 gm_zh32.bin -" "32 gm_s32.bin -" "16 gm_z16.bin -" "32 gm_zh32.bin gm_r32.bin" "16 gm_z16.bin gm_r16.bin" "32 g32t.bin g32r.bin" "32 g32t.bin -" "32 gh32.bin -" "16 g16t.bin g16r.bin" "16 g16t.bin -" "32 grnd.bin -" "16 grnd.bin -" "32 gd_decay.bin -" "32 gd_decayall.bin -" "32 gd_five.bin -" "32 gd_many.bin -" "32 gd_int8.bin -" "32 gd_dz.bin -" "16 gs16_same.bin gs16_ref.bin" "16 gs16_one.bin gs16_ref.bin" "16 gs16_c2.bin gs16_ref.bin" "16 gs16_c30.bin gs16_ref.bin" "16 gs16_c60.bin gs16_ref.bin" "16 gs16_rows.bin gs16_ref.bin" "32 gs32_same.bin gs32_ref.bin" "32 gs32_one.bin gs32_ref.bin" "32 gs32_c2.bin gs32_ref.bin" "32 gs32_c30.bin gs32_ref.bin" "32 gs32_c60.bin gs32_ref.bin" "32 gs32_rows.bin gs32_ref.bin"; do for th in 1 4; do
    ./fdl4_san $a $th 0 $lv 700 > san.out 2> san.err; rc=$?; SANRUNS=$((SANRUNS+1))
    grep -aq " 0 SILENTLY WRONG" san.out || WRONG=$((WRONG+1))
    if [ $rc -ne 0 ]; then SANFAIL=$((SANFAIL+1)); echo "  FAILED level $lv $a threads $th [exit $rc]"; grep -a "ERROR\|SUMMARY\|runtime error" san.err | head -3; grep -a "FAILED\|MISMATCH" san.out | head -2; fi
  done; done; done
  echo "address/undefined sanitizer: $SANRUNS runs of 700 damaged inputs, $SANFAIL with a report, $WRONG without a clean 'silently wrong = 0' line"
  # tiny and edge sizes through the sanitizer build: all zeros, one non-zero, sizes around the switch-on point
  $PY -c "
import numpy as np
r = np.random.default_rng(9)
for n in (1, 7, 255, 256, 257, 4096, 70001):
    f = (r.standard_normal(n) * 0.02).astype(np.float32); z = f.copy(); z[r.random(n) < 0.6] = 0; z.tofile('e_z%d.bin' % n)
    h = np.where(r.random(n) < 0.5, f.astype(np.float16).astype(np.float32), f).astype(np.float32); h.tofile('e_h%d.bin' % n)
    np.zeros(n, np.float32).tofile('e_0%d.bin' % n); o = np.zeros(n, np.float32); o[n // 2] = 1.5; o.tofile('e_1%d.bin' % n)
    m = f.copy(); m[::2] = -0.0; m.tofile('e_m%d.bin' % n)
for name in ('decay', 'five', 'int8', 'dz'):
    a = np.fromfile('gd_' + name + '.bin', np.uint32)
    for n in (255, 256, 257, 300, 1000, 16383, 16385): a[:n].tofile('e_d%s%d.bin' % (name, n))"
  EFAIL=0; ERUNS=0
  for f in e_*.bin; do for lv in 0 1; do ./fdl4_san 32 $f - 1 0 $lv 60 > san.out 2> san.err; rc=$?; ERUNS=$((ERUNS+1))
    if [ $rc -ne 0 ] || ! grep -aq 'BIT-EXACT' san.out || ! grep -aq " 0 SILENTLY WRONG" san.out; then EFAIL=$((EFAIL+1)); echo "  FAILED $f level $lv [exit $rc]"; grep -a "ERROR\|SUMMARY\|runtime error" san.err | head -3; fi; done; done
  echo "edge sizes (1 .. 70001 values; all zeros, one non-zero, minus zeros, mixed): $ERUNS sanitizer runs, $EFAIL failed"
  RFAIL=0; RRUNS=0
  for n in 1 7 8 9 255 256 257 1000 16383 16385 70001; do for w in 16 32; do $PY mk_same.py g${w}r.bin $w er_ $n > /dev/null; for k in same one c2 c30 c60 rows; do for lv in 0 1; do
    ./fdl4_san $w er_$k.bin er_ref.bin 1 0 $lv 60 > san.out 2> san.err; rc=$?; RRUNS=$((RRUNS+1))
    if [ $rc -ne 0 ] || ! grep -aq "BIT-EXACT" san.out || ! grep -aq " 0 SILENTLY WRONG" san.out; then RFAIL=$((RFAIL+1)); echo "  FAILED $w bits, $n values, $k, level $lv [exit $rc]"; grep -a "ERROR\|SUMMARY\|runtime error" san.err | head -3; fi; done; done; done; done
  echo "edge sizes against a reference (1 .. 70001 values; same, one changed, 2% / 30% / 60% changed, rows): $RRUNS sanitizer runs, $RFAIL failed"
  TSFAIL=0; TSRUNS=0
  for lv in 0 1; do for a in "32 bm_z32.bin -" "32 bm_h32.bin -" "32 bm_zh32.bin -" "16 bm_z16.bin -" "32 bm_zh32.bin bm_r32.bin" "32 b32t.bin b32r.bin" "16 b16t.bin b16r.bin" "32 bd_decay.bin -" "32 bd_five.bin -" "32 bd_dz.bin -" "32 bd_int8.bin -" "16 bs16_same.bin bs16_ref.bin" "16 bs16_c2.bin bs16_ref.bin" "16 bs16_c30.bin bs16_ref.bin" "16 bs16_rows.bin bs16_ref.bin" "32 bs32_same.bin bs32_ref.bin" "32 bs32_c30.bin bs32_ref.bin" "32 bs32_rows.bin bs32_ref.bin"; do
    ./fdl4_tsan $a 4 1 $lv 150 > ts.out 2> ts.err; rc=$?; TSRUNS=$((TSRUNS+1))
    if [ $rc -ne 0 ] || grep -q 'WARNING: ThreadSanitizer' ts.err || ! grep -aq 'BIT-EXACT' ts.out; then TSFAIL=$((TSFAIL+1)); echo "  FAILED level $lv $a [exit $rc]"; grep -a -A4 "WARNING: ThreadSanitizer" ts.err | head -6; fi
  done; done
  echo "thread sanitizer: $TSRUNS runs (4 threads, 5 blocks, encode + decode + 150 damaged inputs), $TSFAIL with a report"
  echo "######## speed and size: 0.2.9 against the new source ########"
  printf '%s\n' "true float32 (OLMo-2 7B), 400 MB, single|32|o32.bin|-|float32" "16-bit-valued float32 (Pythia-70m), single|32|x_t32.bin|-|float32" \
    "float16 equal to its reference|16|xs_same.bin|xs_ref.bin|float16" "float16, 2% of the values changed|16|xs_c2.bin|xs_ref.bin|float16" "float16, 30% changed|16|xs_c30.bin|xs_ref.bin|float16" "float16, 60% changed|16|xs_c60.bin|xs_ref.bin|float16" "float16, 30% of the rows changed|16|xs_rows.bin|xs_ref.bin|float16" "float32 (16-bit-valued), 30% changed|32|ys_c30.bin|ys_ref.bin|float32" "float32, 43% of rows 16-bit-origin after weight decay|32|rd_decay.bin|-|float32" "float32, every value of that kind|32|rd_decayall.bin|-|float32" "float32, 8-bit weights times a scale|32|rd_int8.bin|-|float32" "float32, 31% zero rows, 120 MB|32|rm_z32.bin|-|float32" "float32, 37% of rows 16-bit-valued|32|rm_h32.bin|-|float32" "float32, both|32|rm_zh32.bin|-|float32" "float32, half of the values zero at random|32|rm_s32.bin|-|float32" \
    "bfloat16, 30% zero rows|16|rm_z16.bin|-|float16" "float32 both, against an earlier version|32|rm_zh32.bin|rm_r32.bin|float32" \
    "float16 (Pythia-70m), single|16|x_t16.bin|-|float16" "float16, against 1000 steps earlier|16|x_t16.bin|x_r16.bin|float16" "bfloat16, against 1000 steps earlier|16|bf_t.bin|bf_r.bin|float16" > sets.txt
  $PY bench_srv6.py "$NP"
  rm -f x_*.bin b*.bin rm_*.bin rd_*.bin o32.bin e_*.bin xs_*.bin ys_*.bin er_*.bin
fi
echo "######## package ########"
if [ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ]; then $PY -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu > /dev/null 2>&1; $PY -m pip install --quiet transformers > /dev/null 2>&1; fi
( cd pkg && $PY -m pip install . 2>&1 | tail -1 )
mkdir -p run && cd run
for t in test_roundtrip test_robustness test_streaming test_torch_ckpt test_integrations test_hooks test_checkpoint_parts test_reference_blocks; do
  $PY ../pkg/tests/$t.py > t.out 2>&1; rc=$?
  echo "  $t: exit $rc; $(grep -a 'passed\|PASS:' t.out | tail -1)"
  if [ $rc -ne 0 ]; then grep -a "FAIL\|BUG\|Error\|assert" t.out | head -6; fi
done
if [ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ]; then
  echo "######## real fine-tunes against their bases, both profiles ########"
  mkdir -p ../work && cd ../work && $PY ../ft_density.py 2>&1 | grep -av "Warning\|warn("
fi
echo "ALL DONE"
