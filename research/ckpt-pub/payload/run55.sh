#!/usr/bin/env bash
# round 55 (round 54 + canonical NaN in replay.c, test_nan_is_canonical_and_restored, replay speed old/new):
# round 54: mlcodec 51cc51c (exact replay). (1) package tests on four systems; (2) replay.c driver digest on four systems;
# (3) Linux x86 + ARM: replay.c driver under ASAN/UBSAN, and test_replay + 2x5000 damaged step files through sanitizer-built libraries.
cd "$(dirname "$0")"
PY=python3; command -v python3 > /dev/null 2>&1 || PY=python
echo "system: $(uname -s) $(uname -m); $($PY --version 2>&1)"
$PY -m pip install --quiet numpy ziglang > /dev/null 2>&1
CC=""; for c in clang gcc cc; do if command -v $c > /dev/null 2>&1; then CC="$c"; break; fi; done
[ -z "$CC" ] && CC="$PY -m ziglang cc"
FMA=""; case "$(uname -m)" in x86_64|amd64|AMD64) FMA="-mfma";; esac
echo "######## replay.c driver (normal build, -O2, $CC) ########"
if $CC -O2 -ffp-contract=off -fno-fast-math $FMA -o rdrv replay_san.c -lm 2> cc_r.log; then ./rdrv; else echo "BUILD FAILED"; head -5 cc_r.log; fi
$PY -m ziglang cc -O2 -ffp-contract=off -fno-fast-math $FMA -o rdrvz replay_san.c 2> /dev/null && echo "zig build: $(./rdrvz)"
if [ "$(uname -s)" = "Linux" ]; then
  echo "machine: $(nproc) threads; $(lscpu | grep -m1 'Model name' | sed 's/.*: *//'); $(clang --version 2>/dev/null | head -1)"
  echo "######## replay.c driver under address + undefined sanitizer ########"
  clang -O1 -g -ffp-contract=off -fno-fast-math $FMA -fsanitize=address,undefined -fno-sanitize-recover=all -o rdrv_san replay_san.c 2> cc_s.log || { echo "SAN BUILD FAILED"; head -5 cc_s.log; }
  ./rdrv_san > ds.out 2> ds.err; echo "  exit $?: $(cat ds.out)"; grep -a "ERROR\|runtime error\|SUMMARY" ds.err | head -5
  echo "######## sanitizer-built libraries, Python tests and damaged step files ########"
  mkdir -p san
  clang -O1 -g -fPIC -pthread -shared -fvisibility=hidden -fsanitize=address,undefined -fno-sanitize-recover=all -shared-libasan -o san/libfdl4.so pkg/src_c/fdl4.c 2> cc_l1.log || { echo "LIB BUILD FAILED fdl4"; head -3 cc_l1.log; }
  clang -O1 -g -fPIC -pthread -shared -fvisibility=hidden -ffp-contract=off -fno-fast-math $FMA -fsanitize=address,undefined -fno-sanitize-recover=all -shared-libasan -o san/libmlreplay.so pkg/src_c/replay.c 2> cc_l2.log || { echo "LIB BUILD FAILED replay"; head -3 cc_l2.log; }
  RT=$(clang -print-file-name=libclang_rt.asan-$(uname -m).so); [ -f "$RT" ] || RT=$(clang -print-file-name=libclang_rt.asan.so)
  echo "  asan runtime: $RT; asan symbols in the libraries: $(nm -D san/libfdl4.so | grep -c __asan) / $(nm -D san/libmlreplay.so | grep -c __asan)"
  export ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
  ( cd pkg && FDL4_LIB_DIR=$PWD/../san LD_PRELOAD=$RT $PY tests/test_replay.py > ../tr.out 2> ../tr.err; echo "  test_replay with sanitizer libraries: exit $?; $(grep -a 'passed\|PASS' ../tr.out | tail -1)" )
  grep -a "damaged" tr.out | head -2; grep -a "ERROR: AddressSanitizer\|runtime error\|SUMMARY" tr.err | head -5
  FDL4_LIB_DIR=$PWD/san LD_PRELOAD=$RT $PY replay_fuzz.py $PWD/pkg 1000 > fz.out 2> fz.err; echo "  fuzz exit $?"; cat fz.out
  grep -a "ERROR: AddressSanitizer\|runtime error\|SUMMARY" fz.err | head -5
  unset ASAN_OPTIONS UBSAN_OPTIONS
fi
echo "######## replay speed, one thread, adamw_fused32, ns per value (best of 5, 20M values): old (no NaN rule) / new ########"
SO=so; [ "$(uname -s)" = "Darwin" ] && SO=dylib; case "$(uname -s)" in MINGW*|MSYS*) SO=dll;; esac
for i in 1 2 3; do
  $PY -m ziglang cc -shared -O2 -ffp-contract=off -fno-fast-math $FMA -o rold.$SO replay_old.c 2> /dev/null; $PY -m ziglang cc -shared -O2 -ffp-contract=off -fno-fast-math $FMA -o rnew.$SO pkg/src_c/replay.c 2> /dev/null
  echo "  try $i: $($PY rspeed.py $PWD/rold.$SO) / $($PY rspeed.py $PWD/rnew.$SO)"; done
echo "######## package ########"
if [ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ]; then $PY -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu > /dev/null 2>&1; $PY -m pip install --quiet transformers > /dev/null 2>&1; fi
( cd pkg && $PY -m pip install . 2>&1 | tail -1 )
mkdir -p run && cd run
for t in test_roundtrip test_robustness test_streaming test_torch_ckpt test_integrations test_hooks test_checkpoint_parts test_reference_blocks test_auto_profile test_distributed_resharded test_replay; do
  $PY ../pkg/tests/$t.py > t.out 2>&1; rc=$?
  echo "  $t: exit $rc; $(grep -ac PASS t.out) PASS lines; $(grep -a passed t.out | tail -1)"
  if [ $rc -ne 0 ]; then grep -a "FAIL\|BUG\|Error\|assert" t.out | head -6; fi
done
echo "ALL DONE"
