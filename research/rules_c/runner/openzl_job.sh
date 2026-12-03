#!/usr/bin/env bash
# OpenZL itself on Silesia `sao`, on this runner: build its command-line tool, compress with its own `sao` profile,
# train on the file, compress with the trained compressor, decode and compare. Everything it prints is kept: the
# tool reports its own sizes and speeds. OPENZL_STUB=1 replaces clone and build by a fake tool (plumbing check).
R=rules_results_openzl.txt; : > $R; OPENZL_SHORT=1
say() { echo "$@" | tee -a $R; }
say "JOB openzl | $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2) | $(nproc) logical CPUs"
if [ -n "$OPENZL_STUB" ]; then
  mkdir -p ozl && printf '#!/usr/bin/env bash\ncmd=$1; echo "stub zli $*"; for a in "$@"; do last=$a; done; case "$1" in compress|train|decompress) : > /dev/null;; esac\nout=""; while [ $# -gt 0 ]; do case "$1" in -o|--output) out=$2;; esac; shift; done; [ -n "$out" ] && { [ "$cmd" = inspect ] && echo "stub inspect text" > "$out" || cp "$STUB_SRC" "$out"; }; exit 0\n' > ozl/zli && chmod +x ozl/zli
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
one() { # file, name, compress arguments...
  file=$1; name=$2; shift 2
  for rep in 1 2 3; do
    say "RUN | $file | $name | compress, run $rep: $($Z compress "$@" $file --force --output $file.zl 2>&1 | tail -1 | tr '
' ' ')"
    say "RUN | $file | $name | decompress, run $rep: $($Z decompress $file.zl --force --output $file.back 2>&1 | tail -1 | tr '
' ' ')"
  done
  say "SIZE | $file | $name | $(wc -c < $file.zl 2>/dev/null) bytes of $(wc -c < $file) | $(cmp -s $file $file.back && echo exact || echo NOT EXACT)"; rm -f $file.zl $file.back
}
one sao "profile sao, level default (6)" --profile sao
one sao "profile sao, level 9" --profile sao --level 9
one sao "profile serial (generic)" --profile serial
mkdir -p train && cp sao train/
say "--- zli train --profile sao"; T0=$(date +%s); $Z train --profile sao train/ -o trained.zli 2>&1 | tail -4 | tee -a $R; say "train on sao: $(( $(date +%s) - T0 )) s, $(wc -c < trained.zli 2>/dev/null) bytes of compressor"
[ -s trained.zli ] && one sao "trained on this file (zli train --profile sao)" --compressor trained.zli
# what the trained compressor does: every way the tool offers to show its graph
say "--- zli inspect --help"; $Z inspect --help 2>&1 | grep -v "^ *$" | tail -25 | tee -a $R
say "--- zli inspect trained.zli"; $Z inspect trained.zli -o trained.inspect.txt > insp.log 2>&1; cat insp.log trained.inspect.txt 2>&1 | tr -cd '	
 -~' | head -300 | cut -c1-300 | tee -a $R
$Z compress --compressor trained.zli sao --force --output sao.t.zl > /dev/null 2>&1
say "--- zli inspect of a frame written with the trained compressor"; $Z inspect sao.t.zl -o frame.inspect.txt > insp2.log 2>&1; cat insp2.log frame.inspect.txt 2>&1 | tr -cd '	
 -~' | head -150 | cut -c1-300 | tee -a $R
say "--- zli compress --help, options about tracing"; $Z compress --help 2>&1 | grep -i -A2 "trace\|graph\|verbose" | head -20 | tee -a $R
$Z compress --compressor trained.zli sao --force --output sao.t.zl --trace sao.trace --trace-streams-dir tstreams > trace.log 2>&1; say "--- trace of the trained compressor on sao: every stream and node"; python3 trace_dump.py sao.trace 2>&1 | head -400 | cut -c1-300 | tee -a $R; ls tstreams 2>/dev/null | head -60 | tee -a $R
# the two other catalogues with the same 28-byte record (no number, one magnitude, proper motions), rewritten from the
# big-endian files of the Telescope Data Center into the little-endian layout the sao profile reads
if [ -z "$OPENZL_STUB" ]; then
python3 -m pip install -q numpy > pipz.log 2>&1 || tail -2 pipz.log
python3 - <<'PY' 2>&1 | tee -a $R
import io, tarfile, urllib.request, hashlib
import numpy as np
B = "http://tdc-www.harvard.edu/catalogs/"
be = np.dtype([("ra", ">f8"), ("dec", ">f8"), ("sp", "S2"), ("mag", ">i2"), ("pra", ">f4"), ("pdec", ">f4")]); le = np.dtype([(n, be[n].str.replace(">", "<")) for n in be.names])
for out, name, member in (("ppm_le", "PPM", None), ("hipinput_le", "hipinput.tar.gz", "hipinput"), ("sao_le", "SAO", None)):
    d = urllib.request.urlopen(B + name, timeout=600).read()
    if member:
        tf = tarfile.open(fileobj=io.BytesIO(d), mode="r:gz"); hit = [m for m in tf.getmembers() if m.name.split("/")[-1] == member]; assert len(hit) == 1, [m.name for m in tf.getmembers()]; d = tf.extractfile(hit[0]).read()
    h = np.frombuffer(d[:28], ">i4"); assert h[6] == 28 and 28 + abs(int(h[2])) * 28 == len(d), (h, len(d))
    b = h.astype("<i4").tobytes() + np.frombuffer(d[28:], be).astype(le).tobytes(); open(out, "wb").write(b)
    print("CONVERTED | %s | %d bytes | sha256 %s%s" % (out, len(b), hashlib.sha256(b).hexdigest()[:16], " | Silesia sao: " + hashlib.sha256(open("sao", "rb").read()).hexdigest()[:16] if out == "sao_le" else ""))
PY
for f in $([ -n "$OPENZL_SHORT" ] && echo "" || echo "ppm_le hipinput_le"); do
  [ -s $f ] || { say "MISSING $f"; continue; }
  one $f "profile sao, level default (6)" --profile sao
  one $f "profile sao, level 9" --profile sao --level 9
  [ -s trained.zli ] && one $f "compressor trained on sao" --compressor trained.zli
  rm -rf train_$f && mkdir train_$f && cp $f train_$f/
  T0=$(date +%s); $Z train --profile sao train_$f/ -o trained_$f.zli 2>&1 | tail -2 | tee -a $R; say "train on $f: $(( $(date +%s) - T0 )) s"
  [ -s trained_$f.zli ] && one $f "trained on this file" --compressor trained_$f.zli
done
fi
say "--- threads: options with 'thread' in the help texts"; ($Z compress --help; $Z decompress --help; $Z benchmark --help) 2>&1 | grep -i thread | head -8 | tee -a $R
say "JOB DONE openzl"
