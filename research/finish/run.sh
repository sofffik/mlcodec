#!/usr/bin/env bash
# four platforms (bench.yml of sofffik/bench-runner, branch finish): install the package, run every test file, print the
# digest of coded bytes of fixed inputs; on Linux x86-64 also a build under the address and undefined-behaviour sanitizers.
cd "$(dirname "$0")"
echo "system: $(uname -s) $(uname -m) | $(python -V 2>&1)"
python -m pip install -q numpy zstandard gguf > pip.log 2>&1 || tail -3 pip.log
mkdir -p pkg && tar -xzf mlcodec_src.tar.gz -C pkg && python -m pip install -q ./pkg > pip2.log 2>&1 || tail -8 pip2.log
python -c "import mlcodec; print('mlcodec', mlcodec.__version__)"
python xplat_digest.py 2>&1 | tail -2
for t in pkg/tests/test_*.py; do printf '%s: ' "$(basename "$t")"; python "$t" > t.log 2>&1; echo "exit $? | $(tail -1 t.log | cut -c1-140)"; done
if [ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ]; then
  mkdir -p san && gcc -fsanitize=address,undefined -fno-omit-frame-pointer -g -O1 -ffp-contract=off -shared -fPIC -pthread -o san/libfdl4.so pkg/src_c/fdl4.c 2> san.log; echo "sanitizer build exit $?"
  for t in test_low_plane test_checkpoint_parts test_roundtrip test_reference_blocks test_robustness; do
    LD_PRELOAD="$(gcc -print-file-name=libasan.so) $(gcc -print-file-name=libubsan.so)" ASAN_OPTIONS=detect_leaks=0:abort_on_error=0 UBSAN_OPTIONS=print_stacktrace=1 FDL4_LIB_DIR="$PWD/san" python pkg/tests/$t.py > s.log 2>&1
    echo "sanitizers, $t: exit $? | reports: $(grep -c 'ERROR: AddressSanitizer\|runtime error' s.log) | $(tail -1 s.log | cut -c1-120)"
    grep -m3 'ERROR: AddressSanitizer\|runtime error' s.log | cut -c1-200
  done
fi
echo "ALL DONE"
