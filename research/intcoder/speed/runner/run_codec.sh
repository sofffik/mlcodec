#!/usr/bin/env bash
# Free public 4-core runner, integer-coder jobs (workflow codec.yml of the bench-runner repository calls this file as:
# bash w/run_codec.sh <mode> <id>; stdout goes into the encrypted result). Nothing sensitive may be printed.
# INTS_SMOKE=1: local plumbing check (no sudo, no pip, synthetic data); see smoke.sh.
MODE=$1; ID=$2; cd "$(dirname "$0")"; W=$PWD
PY=${PY:-python}
if [ -z "$INTS_SMOKE" ]; then sudo mkdir -p /mnt/work && sudo chown "$USER" /mnt/work; export WORK=/mnt/work; else export WORK=${WORK:-$W/work}; fi
echo "mode $MODE job $ID | $(nproc) cpus | $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2) | $($PY -V 2>&1) | $(cat payload_note.txt 2>/dev/null)"
case "$ID" in 0) J="tests";; 1) J="prof sao era5";; 2) J="prof ckpt";; 3) J="prof tok";; 4) J="tokxz";; 5|6|7|8) J="saovs";; 9|10|11|12) J="prof saoonly";; 13|14) J="where";; 15|16) J="warm";; 17|18|19|20) J="pair";; *) J=unknown;; esac
if [ "$MODE" != "ints" ] || [ "$J" = "unknown" ]; then echo "UNKNOWN mode/job: $MODE $ID"; exit 0; fi
mkdir -p pkg && tar -xzf mlcodec_src.tar.gz -C pkg
if [ -z "$INTS_SMOKE" ]; then
  $PY -m pip install -q numpy zstandard pcodec numcodecs tokenizers > pip.log 2>&1 || tail -3 pip.log
  $PY -m pip install -q ./pkg > pip2.log 2>&1 || tail -5 pip2.log
  CCX="$(command -v clang || command -v cc)"; SO=libfdli.so; PIC=-fPIC
else
  if [ -n "$SMOKE_LIBS" ]; then mkdir -p pkg/mlcodec/_lib && cp "$SMOKE_LIBS"/* pkg/mlcodec/_lib/; else (cd pkg && $PY build_lib.py > ../build.log 2>&1) || tail -5 build.log; fi
  export PYTHONPATH="$W/pkg"; CCX="$PY -m ziglang cc"; SO=fdli.dll; PIC=
  case "$(uname -s)" in Linux*) SO=libfdli.so; PIC=-fPIC; CCX="$(command -v clang || command -v cc)";; esac
fi
LIBS=$($PY -c "import mlcodec, os; print(os.path.join(os.path.dirname(mlcodec.__file__), '_lib'))")
echo "compiler for the timed library: $($CCX --version 2>&1 | head -1 | cut -c1-80)"
set -- $J
if [ "$1" = "tests" ]; then
  $PY pkg/tests/test_ints.py 2>&1 | cut -c1-200 | tail -14 | tee ints_results_tests.txt
  echo "JOB DONE"
elif [ "$1" = "saovs" ]; then
  $PY sao_vs_job.py 2>&1 | grep -v Warn | cut -c1-400 | tail -20
  OZL_STUB=$INTS_SMOKE bash ozl_sao.sh 2>&1 | cut -c1-500 | tee ints_results_openzl.txt
  echo "JOB DONE"
elif [ "$1" = "where" ]; then
  $PY sao_where_job.py 2>&1 | grep -v Warn | cut -c1-300 | tail -80
elif [ "$1" = "warm" ]; then
  WARM_TAG="as is, process 1" $PY sao_warm_job.py 2>&1 | grep -v Warn | cut -c1-400
  WARM_TAG="glibc keeps freed memory (MALLOC_MMAP_THRESHOLD_=256M, MALLOC_TRIM_THRESHOLD_=512M)" MALLOC_MMAP_THRESHOLD_=268435456 MALLOC_TRIM_THRESHOLD_=536870912 $PY sao_warm_job.py 2>&1 | grep -v Warn | cut -c1-400
  WARM_TAG="as is, process 3" $PY sao_warm_job.py 2>&1 | grep -v Warn | cut -c1-400
  echo "JOB DONE"
elif [ "$1" = "pair" ]; then
  OZL_STUB=$INTS_SMOKE bash ozl_pair.sh 2>&1 | cut -c1-400 | tee ints_results_pair.txt
  echo "JOB DONE"
elif [ "$1" = "tokxz" ]; then
  XE=lzma_cost; [ -n "$INTS_SMOKE" ] && [ "$SO" = "fdli.dll" ] && XE=lzma_cost.exe
  $CCX -O2 -o $XE lzma_cost.c -lm 2>&1 | tail -3; $PY test_lzma_cost.py ./$XE 2>&1 | tail -1
  $PY tok_xz_job.py ./$XE 2>&1 | grep -v Warn | cut -c1-900 | tail -200
elif [ "$1" = "prof" ]; then
  shift
  mkdir -p proflib baselib && cp "$LIBS"/* proflib/ && $CCX -O3 -shared $PIC -fvisibility=hidden -DFDLI_PROF -o proflib/$SO pkg/src_c/fdli.c 2>&1 | tail -5
  [ -f fdli_base.c ] && $CCX -O3 -shared $PIC -fvisibility=hidden -DFDLI_PROF -o baselib/$SO fdli_base.c 2>&1 | tail -5 && export FDLI_BASE_LIB="$W/baselib/$SO"
  [ "$1" = "saoonly" ] && set -- sao && export NO_OZL=1
  FDL4_LIB_DIR="$W/proflib" $PY prof_job.py "$@" 2>&1 | grep -v Warn | cut -c1-900 | tail -400
  case " $* " in *" sao "*) [ -n "$NO_OZL" ] || OZL_STUB=$INTS_SMOKE bash ozl_sao.sh 2>&1 | cut -c1-500 | tee ints_results_openzl.txt;; esac
fi
echo "FILES: $(ls *results*.txt 2>/dev/null | tr '\n' ' ')"
