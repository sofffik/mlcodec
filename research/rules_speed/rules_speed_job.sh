#!/usr/bin/env bash
# rules-speed on a runner: the old tree (dev) and the new tree (branch rules-speed), each built with the repository's
# build_lib.py; sao encoded by both (the streams must be equal byte for byte); the new tree's rule and frozen-format
# tests; then ROUNDS rounds, each one child process per tree in rotating order, K decodes per child (one thread).
# Needs old.tgz and new.tgz (git archive of each tree) next to this script.
R=rules_speed_results.txt; : > $R
say() { echo "$@" | tee -a $R; }
PY=${PY:-python3}
say "JOB rulesspeed | $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2) | $(uname -m) | $(nproc) logical CPUs | $($PY -V 2>&1)"
W=$PWD; ROUNDS=${ROUNDS:-12}; K=${K:-10}
unset FDL4_LIB_DIR                                # each tree must load the library it built
for t in old new; do mkdir -p $t && tar -xzf $t.tgz -C $t && (cd $t && $PY build_lib.py 2>&1 | grep -E "built .*fdlr|failed" | sed "s/^/$t: /" | tee -a ../$R); done
$PY -m pip install -q numpy > pip.log 2>&1 || tail -2 pip.log
D=${WORK:-$W/work}; mkdir -p "$D"
if [ -n "$RULES_SMOKE" ]; then cp "$MLCODEC_SAO" "$D/sao"; else
  [ -f "$D/sao" ] || { curl -sL -o "$D/sao.bz2" https://sun.aei.polsl.pl/~sdeor/corpus/sao.bz2 && bunzip2 -f "$D/sao.bz2"; }
fi
say "sao $(stat -c %s "$D/sao" 2>/dev/null || wc -c < "$D/sao") bytes"
ENC='import sys; sys.path.insert(0, sys.argv[1]); import numpy as np; from mlcodec import rules
DT = np.dtype([("ra", "<f8"), ("dec", "<f8"), ("sp", "S2"), ("mag", "<i2"), ("pra", "<f4"), ("pdec", "<f4")])
d = open(sys.argv[2], "rb").read(); open(sys.argv[3], "wb").write(rules.encode_records(d, DT, 28, threads=1))'
for t in old new; do $PY -c "$ENC" $t "$D/sao" "$D/blob_$t" || say "ENCODE FAILED $t"; done
cmp -s "$D/blob_old" "$D/blob_new" && say "STREAMS | old and new encode sao to the same $(wc -c < "$D/blob_new") bytes" || say "STREAMS | DIFFER"
[ -z "$RULES_SMOKE" ] && export MLCODEC_SAO="$D/sao"    # the real file: test_rules_c then checks sao too
for tt in test_format_frozen test_rules test_rules_c test_rules_damage; do
  (cd new && timeout 900 $PY tests/$tt.py > ../t_$tt.log 2>&1); say "TEST | new | $tt | exit $? | $(tail -1 t_$tt.log | cut -c1-150)"
done
set -- old new
for r in $(seq 1 $ROUNDS); do
  for t in "$@"; do
    $PY speed_child.py $t "$D/blob_new" "$D/sao" $K 2>&1 | sed "s/^/ROW | $t | r$r | /" >> $R
  done
  set -- "${@:2}" "$1"
done
$PY speed_summary.py $R | tee -a $R.summary; cat $R.summary >> $R
say "JOB DONE rulesspeed"
