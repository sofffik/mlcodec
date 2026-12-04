#!/usr/bin/env bash
# sao, ours against OpenZL trained, on ONE machine with the two measured in turn: OpenZL is built and trained once,
# then 5 rounds of (our decode, best of 15, in a fresh process) and (OpenZL decompress x3, its own timing).
# Every decode is checked. OZL_STUB=1: no OpenZL (plumbing check).
PY=${PY:-python}; S=${WORK:-.}/sao
$PY sao_vs_job.py 2>&1 | grep "^SAOVS\|^OURS\|Traceback\|Error" | cut -c1-300           # also fetches sao
if [ -n "$OZL_STUB" ]; then echo "PAIR | stub: no OpenZL"; for r in 1 2; do echo "PAIR | round $r | ours $($PY sao_vs_job.py 2>&1 | grep '^OURS' | grep -o 'decode [0-9.]* ms')"; done; exit 0; fi
T0=$(date +%s)
git clone -q --depth 1 -b release https://github.com/facebook/openzl.git ozl 2>&1 | tail -2
(cd ozl && make zli -j4 > build.log 2>&1); echo "PAIR | OpenZL $(git -C ozl rev-parse --short HEAD) built, exit $? in $(( $(date +%s) - T0 )) s"
Z=$PWD/ozl/zli; [ -x "$Z" ] || { echo "OPENZL NOT BUILT"; exit 0; }
mkdir -p train && cp "$S" train/sao; T0=$(date +%s)
$Z train --profile sao train/ -o trained.zli > train.log 2>&1; echo "PAIR | trained in $(( $(date +%s) - T0 )) s"
$Z compress --compressor trained.zli "$S" --force --output sao.zl > /dev/null 2>&1
echo "PAIR | OpenZL trained $(wc -c < sao.zl) bytes"
for r in 1 2 3 4 5; do
  o=$($PY sao_vs_job.py 2>&1 | grep '^OURS' | grep -o 'decode [0-9.]* ms.*')
  z=""
  for k in 1 2 3; do
    z="$z $($Z decompress sao.zl --force --output sao.back 2>&1 | tail -1 | grep -o 'in [0-9.]* ms')"
    cmp -s "$S" sao.back || z="$z NOT EXACT"
  done
  echo "PAIR | round $r | ours $o | OpenZL$z"
done
