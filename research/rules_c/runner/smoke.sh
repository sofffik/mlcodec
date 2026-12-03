#!/usr/bin/env bash
# Plumbing check of the runner jobs BEFORE any remote run: the workflow's own steps (decrypt, unpack, run, pack the
# results, encrypt) are replayed here for every job id, on local samples and with a stub in place of the OpenZL build.
# It checks the launcher, the packing, the file names the workflow collects and the end markers - not the numbers.
# usage: smoke.sh <repo root> <scratch folder> [ids...]      needs MLCODEC_SAO, MLCODEC_ERA5, MLCODEC_WESTERMO
set -u
ROOT=$1; S=$2; shift 2; IDS=${*:-0 1 2 3 4 5 6 7 8 9 10 11 12 99}
rm -rf "$S"; mkdir -p "$S"; cd "$S" || exit 1
bash "$ROOT/research/rules_c/runner/pack.sh" "$ROOT" "$S/payload" > pack.log 2>&1 || { echo "SMOKE FAIL: pack"; cat pack.log; exit 1; }
export KEY=smoke0123456789
tar -czf - -C payload . | openssl enc -aes-256-cbc -pbkdf2 -pass env:KEY -out payload_codec.enc
fail=0
for id in $IDS; do
  rm -rf w out out.tgz; mkdir w
  openssl enc -d -aes-256-cbc -pbkdf2 -pass env:KEY -in payload_codec.enc | tar -xz -C w
  sed -i 's/\r$//' w/*.sh
  RULES_SMOKE=1 CHG_SMOKE=1 DEPTH_SMOKE=1 CATXF_SMOKE=1 FK_LIB="${FK_LIB:-./libfk.so}" PWC_LIB="${PWC_LIB:-./libpwc.so}" CHG_BIN="${CHG_BIN:-./chg}" OPENZL_STUB=1 FDL4_LIB_DIR="$ROOT/mlcodec/_lib" bash w/run_codec.sh rules $id > w/result.txt 2>&1 || true
  tar -czf out.tgz -C w result.txt $(cd w && ls *results*.txt unpack_ab.txt *.jsonl 2>/dev/null)
  openssl enc -aes-256-cbc -pbkdf2 -pass env:KEY -in out.tgz -out "result-$id.enc"
  mkdir out; openssl enc -d -aes-256-cbc -pbkdf2 -pass env:KEY -in "result-$id.enc" | tar -xz -C out
  bad=$(grep -i -c "traceback\|syntax error\|command not found\|unexpected\|no such file\|NOT EXACT\|DOWNLOAD FAILED\|exit [1-9]" out/result.txt)
  done_=$(grep -c "JOB DONE" out/result.txt); files=$(ls out/*results*.txt 2>/dev/null | grep -v "^out/result.txt" | wc -l); rows=$(grep -c "^ROW|^VAR|^TEST|^HASH|^SIZE|^CODER|^ALIGN" out/result.txt)\|^VAR\|^TEST\|^HASH\|^SIZE" out/result.txt)
  if [ "$id" = "99" ]; then
    grep -q "UNKNOWN mode/job" out/result.txt && echo "smoke id 99: refused as unknown - ok" || { echo "SMOKE FAIL id 99: an unknown job id was not refused"; fail=1; }
  elif [ "$bad" != "0" ] || [ "$done_" = "0" ] || [ "$files" = "0" ] || [ "$rows" = "0" ]; then
    echo "SMOKE FAIL id $id: bad lines $bad, JOB DONE $done_, result files $files, rows $rows"; grep -i -n "traceback\|syntax error\|command not found\|unexpected\|no such file\|NOT EXACT\|DOWNLOAD FAILED\|exit [1-9]\|Error" out/result.txt | head -8; tail -4 out/result.txt | cut -c1-240; fail=1
  else
    echo "smoke id $id: ok ($rows rows, $(wc -l < out/result.txt) lines, files: $(cd out && ls | tr '\n' ' '))"
  fi
  cp out/result.txt "result-$id.txt"
done
[ "$fail" = "0" ] && echo "SMOKE PASSED" || echo "SMOKE FAILED"
exit $fail
