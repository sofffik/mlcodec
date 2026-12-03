#!/usr/bin/env bash
# OpenZL on Silesia sao in the same job as our decoder (adapted from research/rules_c/runner/openzl_job.sh of branch
# rules-c): build the zli tool, compress with its sao profile (default level and 9), train on the file, compress with
# the trained compressor; three runs each, decode and compare. zli prints its own speeds; the wall time of the
# decompress call (process start included) is printed next to it. OZL_STUB=1: nothing is built (plumbing check).
say() { echo "$@"; }
if [ -n "$OZL_STUB" ]; then say "OPENZL | stub: not built in the plumbing check"; exit 0; fi
T0=$(date +%s)
git clone -q --depth 1 -b release https://github.com/facebook/openzl.git ozl 2>&1 | tail -2
say "OPENZL | commit $(git -C ozl rev-parse HEAD 2>/dev/null) ($(git -C ozl log -1 --format=%cd --date=short 2>/dev/null)), branch release"
(cd ozl && make zli -j4 > build.log 2>&1); say "OPENZL | build exit $? in $(( $(date +%s) - T0 )) s"
Z=$PWD/ozl/zli; S=${WORK:-.}/sao
[ -x "$Z" ] || { say "OPENZL NOT BUILT"; tail -20 ozl/build.log | cut -c1-200; exit 0; }
[ -s "$S" ] || { curl -sL --fail --retry 3 -o sao.bz2 https://sun.aei.polsl.pl/~sdeor/corpus/sao.bz2 && bunzip2 -c sao.bz2 > "$S"; }
one() { # name, compress arguments...
  name=$1; shift
  for rep in 1 2 3; do
    c=$($Z compress "$@" "$S" --force --output sao.zl 2>&1 | tail -1 | tr '\n' ' ')
    t0=$(date +%s%N); d=$($Z decompress sao.zl --force --output sao.back 2>&1 | tail -1 | tr '\n' ' '); t1=$(date +%s%N)
    say "OPENZL RUN | $name | run $rep | compress: $c | decompress: $d | decompress wall $(( (t1 - t0) / 1000 )) us"
  done
  say "OPENZL SIZE | $name | $(wc -c < sao.zl) bytes of $(wc -c < "$S") | $(cmp -s "$S" sao.back && echo exact || echo NOT EXACT)"; rm -f sao.zl sao.back
}
one "profile sao, default level" --profile sao
one "profile sao, level 9" --profile sao --level 9
mkdir -p train && cp "$S" train/sao
T0=$(date +%s); $Z train --profile sao train/ -o trained.zli 2>&1 | tail -2; say "OPENZL | training on sao: $(( $(date +%s) - T0 )) s"
[ -s trained.zli ] && one "trained on this file" --compressor trained.zli
