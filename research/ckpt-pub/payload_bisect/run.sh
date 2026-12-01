#!/usr/bin/env bash
# round 34: second pass on the narrowing paths (zero low halves tested at once; general conversion sampled only when it can apply).
# As round 33: the fix for the 12-15% loss on 16-bit-valued float32 (general 16-bit conversion tried before counting): speed against 0.2.9
# and the round-30 source, hashes on every system, sanitizers on the changed encoder path.
cd "$(dirname "$0")"
PY=python3; command -v python3 > /dev/null 2>&1 || PY=python
echo "system: $(uname -s) $(uname -m)"
$PY -m pip install --quiet numpy > /dev/null 2>&1
CC=""; for c in clang gcc cc; do if command -v $c > /dev/null 2>&1; then CC=$c; break; fi; done
$PY mk_small.py > /dev/null
$PY -c "import numpy as np; np.fromfile('g16t.bin', np.float16).astype(np.float32).tofile('gh32.bin')"
$PY mk_mixed_s.py g32t.bin gh32.bin gm_ 1200003 > /dev/null
$PY mk_dict.py g32t.bin gh32.bin gd_ 1200003 > /dev/null
$PY -c "
import numpy as np
a = np.fromfile('gh32.bin', np.float32); s = a.copy(); s[::997] = np.float32(3e-6); s.tofile('gsub.bin')          # 16-bit floats with subnormal halves in every block
t = s.copy(); t[700001] = np.float32(0.0123456); t.tofile('gsub1.bin')                                              # the same with one value that is no 16-bit float"
LIST='"32 g32t.bin g32r.bin" "32 g32t.bin -" "32 gh32.bin -" "32 gsub.bin -" "32 gsub1.bin -" "32 gm_z32.bin -" "32 gm_h32.bin -" "32 gm_zh32.bin -" "32 gd_decay.bin -" "32 gd_five.bin -" "32 gd_int8.bin -" "32 gd_dz.bin -" "16 g16t.bin -"'
echo "######## self-test of the fixed source: coded-bytes hash per case (same on every system, and same as the round-30 source), 200 damaged inputs each ########"
if $CC -O3 -pthread -DFDL4_MAIN -o fdl4_self i_current/fdl4.c 2> cc_self.log && $CC -O3 -pthread -DFDL4_MAIN -o fdl4_old e_round30/fdl4.c 2>> cc_self.log; then
  for lv in 0 1; do eval "for a in $LIST; do ./fdl4_self \$a 2 0 $lv 200 > s.out 2>&1; rc=\$?; ./fdl4_old \$a 2 0 $lv 0 > o.out 2>&1
    hn=\$(grep -ao 'code_hash=[0-9a-f]*' s.out | head -1); ho=\$(grep -ao 'code_hash=[0-9a-f]*' o.out | head -1)
    echo \"  level $lv \$a: \$(grep -a 'BIT-EXACT\|FAILED\|MISMATCH' s.out | sed 's/.*pct=\([0-9.]*\).*code_hash=\([0-9a-f]*\).*\(BIT-EXACT\)/\1% \2 \3/' | head -1) | \$(grep -a 'damaged-input' s.out | sed 's/.*trials, //') | \$([ \"\$hn\" = \"\$ho\" ] && echo same-as-round-30 || echo DIFFERS-FROM-ROUND-30) [exit \$rc]\"; done"; done
else echo "  SELF-TEST BUILD FAILED"; head -5 cc_self.log; fi
[ "$(uname -s)" = "Linux" ] || { echo "ALL DONE"; exit 0; }
echo "machine: $(nproc) threads; $(lscpu | grep -m1 'Model name' | sed 's/.*: *//'); $(clang --version 2>/dev/null | head -1)"
clang -O1 -g -pthread -fsanitize=address,undefined -fno-sanitize-recover=all -DFDL4_MAIN -o fdl4_san i_current/fdl4.c || echo "COMPILE FAILED sanitizer build"
SANFAIL=0; SANRUNS=0
for lv in 0 1; do eval "for a in $LIST; do for th in 1 4; do ./fdl4_san \$a \$th 0 $lv 300 > san.out 2> san.err; rc=\$?; SANRUNS=\$((SANRUNS+1))
  if [ \$rc -ne 0 ] || ! grep -aq ' 0 SILENTLY WRONG' san.out; then SANFAIL=\$((SANFAIL+1)); echo \"  FAILED level $lv \$a threads \$th [exit \$rc]\"; grep -a 'ERROR\|SUMMARY\|runtime error' san.err | head -3; fi; done; done"; done
echo "address/undefined sanitizer: $SANRUNS runs of 300 damaged inputs, $SANFAIL failed"
VARS="a_029 e_round30 h_round33 i_current"
for v in $VARS; do clang -O3 -pthread -DFDL4_MAIN -o x_$v $v/fdl4.c || echo "COMPILE FAILED $v"; done
for s in 100000 101000; do curl -sL --fail -o p$s.st "https://huggingface.co/EleutherAI/pythia-70m/resolve/step$s/model.safetensors" || echo "DOWNLOAD FAILED $s"; done
$PY prep.py p100000.st p101000.st x 1 > /dev/null; rm -f p*.st
$PY -c "
import numpy as np
a = np.fromfile('x_t32.bin', np.uint32); (a & 0xFFFF0000).astype(np.uint32).tofile('bf32.bin')
r = np.random.default_rng(3); (r.standard_normal(a.size) * 0.02).astype(np.float32).tofile('f32.bin')
print('inputs: %d values each' % a.size)"
echo "variants: a = 0.2.9; e = source of rounds 30-32; h = round 33 (general 16-bit conversion before the count); i = current"
$PY bench.py "$(echo $VARS | tr ' ' ',')"
echo "ALL DONE"
