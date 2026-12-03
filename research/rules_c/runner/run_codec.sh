#!/usr/bin/env bash
# Free public 4-core runner, whole-number-rule jobs (workflow codec.yml of the bench-runner repository calls this file
# as: bash w/run_codec.sh <mode> <id>, stdout goes into the encrypted result). Nothing sensitive may be printed.
# RULES_SMOKE=1: local plumbing check (no sudo, no pip, local data); see smoke.sh.
MODE=$1; ID=$2; cd "$(dirname "$0")"; W=$PWD
PY=${PY:-python}
if [ -z "$RULES_SMOKE" ]; then sudo mkdir -p /mnt/work && sudo chown "$USER" /mnt/work; export WORK=/mnt/work; else export WORK=${WORK:-$W/work}; fi
echo "mode $MODE job $ID | $(nproc) cpus | $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2) | $($PY -V 2>&1)"
case "$ID" in 0) J=tests;; 1) J=sao;; 2) J=era5lab;; 3) J=westermo;; 4) J=era5new;; 5) J=era5lev;; 6) J=openzl;; 7) J=tables;; 8) J=rates2;; *) J=unknown;; esac
if [ "$MODE" != "rules" ] || [ "$J" = "unknown" ]; then echo "UNKNOWN mode/job: $MODE $ID"; exit 0; fi
if [ "$J" = "openzl" ]; then
  bash openzl_job.sh 2>&1 | cut -c1-400 | tail -260
else
  if [ -z "$RULES_SMOKE" ]; then
    $PY -m pip install -q numpy zstandard pcodec numcodecs pandas pyarrow netCDF4 > pip.log 2>&1 || tail -3 pip.log
    mkdir -p pkg && tar -xzf mlcodec_src.tar.gz -C pkg && $PY -m pip install -q ./pkg > pip2.log 2>&1 || tail -5 pip2.log
  else
    mkdir -p pkg && tar -xzf mlcodec_src.tar.gz -C pkg; export PYTHONPATH="$W/pkg"
  fi
  $PY rules_job.py "$J" 2>&1 | grep -v Warn | cut -c1-700 | tail -500
fi
echo "FILES: $(ls *results*.txt 2>/dev/null | tr '\n' ' ')"
