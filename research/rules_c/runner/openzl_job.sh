#!/usr/bin/env bash
# OpenZL itself on Silesia `sao`, on this runner: build its command-line tool, compress with its own `sao` profile,
# train on the file, compress with the trained compressor, decode and compare. Everything it prints is kept: the
# tool reports its own sizes and speeds. OPENZL_STUB=1 replaces clone and build by a fake tool (plumbing check).
R=rules_results_openzl.txt; : > $R
say() { echo "$@" | tee -a $R; }
say "JOB openzl | $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2) | $(nproc) logical CPUs"
if [ -n "$OPENZL_STUB" ]; then
  mkdir -p ozl && printf '#!/usr/bin/env bash\necho "stub zli $*"; for a in "$@"; do last=$a; done; case "$1" in compress|train|decompress) : > /dev/null;; esac\nout=""; while [ $# -gt 0 ]; do case "$1" in -o|--output) out=$2;; esac; shift; done; [ -n "$out" ] && cp "$STUB_SRC" "$out"; exit 0\n' > ozl/zli && chmod +x ozl/zli
  export STUB_SRC=$PWD/sao; head -c 100000 /dev/urandom > sao 2>/dev/null || echo data > sao
else
  T0=$(date +%s)
  git clone -q --depth 1 -b release https://github.com/facebook/openzl.git ozl 2>&1 | tail -2
  say "OpenZL commit $(git -C ozl rev-parse HEAD 2>/dev/null) ($(git -C ozl log -1 --format=%cd --date=short 2>/dev/null)), branch release"
  (cd ozl && make zli -j4 > build.log 2>&1); say "build: exit $? in $(( $(date +%s) - T0 )) s; $(tail -1 ozl/build.log | cut -c1-200)"
  curl -sL --fail --retry 3 -o sao.bz2 https://sun.aei.polsl.pl/~sdeor/corpus/sao.bz2 && bunzip2 -f sao.bz2
fi
Z=$PWD/ozl/zli
if [ ! -x "$Z" ]; then say "OPENZL NOT BUILT: no zli binary"; tail -30 ozl/build.log | cut -c1-300 | tee -a $R; say "JOB DONE openzl (not built)"; exit 0; fi
say "sao: $(wc -c < sao) bytes"
say "--- zli --help"; $Z --help 2>&1 | head -40 | tee -a $R
say "--- zli list-profiles"; $Z list-profiles 2>&1 | head -60 | tee -a $R
say "--- zli compress --help"; $Z compress --help 2>&1 | head -40 | tee -a $R
say "--- zli train --help"; $Z train --help 2>&1 | head -40 | tee -a $R
say "--- zli benchmark --help"; $Z benchmark --help 2>&1 | head -30 | tee -a $R
one() { # name, compress arguments...
  name=$1; shift
  for rep in 1 2 3; do
    say "RUN | $name | compress, run $rep: $($Z compress "$@" sao --output sao.zl 2>&1 | tail -2 | tr '\n' ' ')"
    say "RUN | $name | decompress, run $rep: $($Z decompress sao.zl --output sao.back 2>&1 | tail -2 | tr '\n' ' ')"
  done
  say "SIZE | $name | $(wc -c < sao.zl 2>/dev/null) bytes | $(cmp -s sao sao.back && echo exact || echo NOT EXACT)"; rm -f sao.zl sao.back
}
one "profile sao, level default" --profile sao
one "profile sao, level 9" --profile sao --level 9
one "profile serial (generic)" --profile serial
mkdir -p train && cp sao train/
say "--- zli train --profile sao"; T0=$(date +%s); $Z train --profile sao train/ -o trained.zli 2>&1 | tail -6 | tee -a $R; say "train: $(( $(date +%s) - T0 )) s, $(wc -c < trained.zli 2>/dev/null) bytes of compressor"
[ -s trained.zli ] && one "trained on this file (zli train --profile sao)" --compressor trained.zli
say "--- threads: options with 'thread' in the help texts"; ($Z compress --help; $Z decompress --help; $Z benchmark --help) 2>&1 | grep -i thread | head -8 | tee -a $R
say "JOB DONE openzl"
