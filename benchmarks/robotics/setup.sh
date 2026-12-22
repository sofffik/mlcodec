#!/usr/bin/env bash
# Linux x86-64 setup: Python packages, OpenZL command-line tool, ALP reference code. Run from the work directory.
here=$(cd "$(dirname "$0")" && pwd)
pip install -q mlcodec==0.2.12 pcodec==1.1.0 fpzip==1.2.5 blosc2 zstandard==0.26.0 zarr h5py pyarrow > pip.log 2>&1 & P=$!
[ -x ozl/zli ] || { git clone -q --depth 1 -b release https://github.com/facebook/openzl.git ozl && make -C ozl zli -j8 > ozl.log 2>&1; } & Z=$!
build_alp() {
  [ -d alp ] || git clone -q --depth 1 https://github.com/cwida/ALP.git alp
  mkdir -p alp_o; for f in "$here"/alp_bench.cpp alp/src/fastlanes_*.cpp; do g++ -O3 -march=native -std=c++17 -Ialp/include -c "$f" -o alp_o/$(basename "$f" .cpp).o & done; wait
  g++ alp_o/*.o -o alp_bench
}
build_alp > alp.log 2>&1 & A=$!
wait $P; echo "pip exit $?"; wait $Z; echo "openzl exit $? $(git -C ozl rev-parse --short HEAD)"; wait $A; echo "alp exit $? $(git -C alp rev-parse --short HEAD)"
pip list 2>/dev/null | grep -iE "^(mlcodec|pcodec|fpzip|blosc2|zstandard|zarr|h5py|pyarrow|numpy|python-blosc2) " | tr -s ' ' | tr '\n' ';'; echo
