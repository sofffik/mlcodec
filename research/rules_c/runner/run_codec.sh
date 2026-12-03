#!/usr/bin/env bash
# Free public 4-core runner, whole-number-rule jobs (workflow codec.yml of the bench-runner repository calls this file
# as: bash w/run_codec.sh <mode> <id>, stdout goes into the encrypted result). Nothing sensitive may be printed.
# RULES_SMOKE=1: local plumbing check (no sudo, no pip, local data); see smoke.sh.
MODE=$1; ID=$2; cd "$(dirname "$0")"; W=$PWD
PY=${PY:-python}
if [ -z "$RULES_SMOKE" ]; then sudo mkdir -p /mnt/work && sudo chown "$USER" /mnt/work; export WORK=/mnt/work; else export WORK=${WORK:-$W/work}; fi
echo "mode $MODE job $ID | $(nproc) cpus | $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2) | $($PY -V 2>&1)"
case "$ID" in 0) J=tests;; 1) J=sao;; 2) J=era5lab;; 3) J=westermo;; 4) J=era5new;; 5) J=era5lev;; 6) J=openzl;; 7) J=tables;; 8) J=rates2;; 9) J=chgraph;; 10) J=calib;; 11) J=depth;; 12) J=catxf;; 13) J=chgdiag;; 14) J=depthdiag;; 15) J=saoprof;; 16) J=saovs;; *) J=unknown;; esac
if [ "$MODE" != "rules" ] || [ "$J" = "unknown" ]; then echo "UNKNOWN mode/job: $MODE $ID"; exit 0; fi
if [ "$J" = "saovs" ]; then
  # OpenZL trained and ours on sao on ONE machine: its build, training and timed decode, then our decode split
  bash openzl_job.sh 2>&1 | cut -c1-400 | grep -E "^(JOB|SIZE|RUN|train|---|Trained|1 files)" | tail -60
  if [ -z "$RULES_SMOKE" ]; then
    $PY -m pip install -q numpy zstandard pcodec > pip.log 2>&1 || tail -3 pip.log
    mkdir -p pkg && tar -xzf mlcodec_src.tar.gz -C pkg && $PY -m pip install -q ./pkg > pip2.log 2>&1 || tail -5 pip2.log
  else
    mkdir -p pkg && tar -xzf mlcodec_src.tar.gz -C pkg; export PYTHONPATH="$W/pkg"
  fi
  $PY rules_job.py saoprof 2>&1 | grep -v Warn | cut -c1-400 | tail -60
elif [ "$J" = "openzl" ]; then
  bash openzl_job.sh 2>&1 | cut -c1-400 | tail -260
elif [ "$J" = "catxf" ]; then
  if [ -z "$RULES_SMOKE" ]; then
    $PY -m pip install -q numpy > pip.log 2>&1 || tail -3 pip.log
    mkdir -p pkg && tar -xzf mlcodec_src.tar.gz -C pkg && $PY -m pip install -q ./pkg > pip2.log 2>&1 || tail -5 pip2.log
    bash build_fk.sh cc 2>&1 | tail -3
  else
    mkdir -p pkg && tar -xzf mlcodec_src.tar.gz -C pkg; export PYTHONPATH="$W/pkg"
  fi
  $PY catxf_job.py 2>&1 | grep -v Warn | cut -c1-400 | tail -200
elif [ "$J" = "depth" ] || [ "$J" = "depthdiag" ]; then
  [ "$J" = "depthdiag" ] && export DEPTH_DIAG_ONLY=1
  if [ -z "$RULES_SMOKE" ]; then
    (sudo apt-get update -qq && sudo apt-get install -y -qq libjxl-tools) > apt.log 2>&1 || tail -3 apt.log
    $PY -m pip install -q numpy zstandard pillow lz4 rosbags > pip.log 2>&1 || tail -3 pip.log
    cc -O3 -shared -fPIC -o libpwc.so pwc.c 2>&1 | tail -5
    echo "tools: $(cjxl --version 2>&1 | head -1 | cut -c1-50) | $(cc --version | head -1)"
  fi
  $PY depth_job.py 2>&1 | grep -v Warn | cut -c1-400 | tail -200
elif [ "$J" = "chgdiag" ]; then
  [ -z "$RULES_SMOKE" ] && { $PY -m pip install -q numpy > pip.log 2>&1 || tail -3 pip.log; cc -O3 -mavx2 -ffp-contract=off -pthread -o chg chg.c -lm 2>&1 | tail -5; }
  CHG_DIAG_ONLY=1 $PY chg_job.py 2>&1 | grep -v Warn | cut -c1-400 | tail -200
elif [ "$J" = "chgraph" ]; then
  if [ -z "$RULES_SMOKE" ]; then
    (sudo apt-get update -qq && sudo apt-get install -y -qq ffmpeg wavpack) > apt.log 2>&1 || tail -3 apt.log
    $PY -m pip install -q numpy zstandard mtscomp tqdm > pip.log 2>&1 || tail -3 pip.log
    cc -O3 -mavx2 -ffp-contract=off -pthread -o chg chg.c -lm 2>&1 | tail -5
    echo "tools: $(ffmpeg -version 2>/dev/null | head -1 | cut -c1-40) | $(wavpack --version 2>/dev/null | head -1) | $(cc --version | head -1)"
  fi
  $PY chg_job.py 2>&1 | grep -v Warn | cut -c1-400 | tail -200
else
  if [ -z "$RULES_SMOKE" ]; then
    $PY -m pip install -q numpy zstandard pcodec numcodecs pandas pyarrow netCDF4 > pip.log 2>&1 || tail -3 pip.log
    if [ "$J" = "calib" ]; then $PY -m pip install -q astropy > pip3.log 2>&1 || tail -3 pip3.log; (sudo apt-get update -qq && sudo apt-get install -y -qq libjxl-tools) > apt.log 2>&1 || tail -3 apt.log; fi
    mkdir -p pkg && tar -xzf mlcodec_src.tar.gz -C pkg && $PY -m pip install -q ./pkg > pip2.log 2>&1 || tail -5 pip2.log
  else
    mkdir -p pkg && tar -xzf mlcodec_src.tar.gz -C pkg; export PYTHONPATH="$W/pkg"
  fi
  $PY rules_job.py "$J" 2>&1 | grep -v Warn | cut -c1-700 | tail -500
fi
echo "FILES: $(ls *results*.txt 2>/dev/null | tr '\n' ' ')"
