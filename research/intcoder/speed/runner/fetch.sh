#!/usr/bin/env bash
# Wait for a run of the integer-coder jobs, download and decrypt its results. usage: fetch.sh <run id> <out folder>
RUN=$1; OUT=$2; KEYFILE=${KEYFILE:-/c/tmp/ckpt-pub/key.txt}; export KEY=$(tr -d '\r\n' < "$KEYFILE")
for i in $(seq 1 ${WAIT_MIN:-360}); do st=$(gh run view "$RUN" --repo sofffik/bench-runner --json status --jq .status 2>/dev/null); [ "$st" = "completed" ] && break; sleep 60; done
[ "$st" = "completed" ] || { echo "run $RUN still $st"; exit 2; }
rm -rf "$OUT/art"; mkdir -p "$OUT/art"; gh run download "$RUN" --repo sofffik/bench-runner --dir "$OUT/art" 2>&1 | tail -1
for f in "$OUT"/art/*/*.enc; do n=$(basename "$f" .enc); mkdir -p "$OUT/$n"; (cd "$OUT/$n" && openssl enc -d -aes-256-cbc -pbkdf2 -pass env:KEY -in "../art/$n/$n.enc" | tar -xz 2>/dev/null); done
rm -rf "$OUT/art"
gh run view "$RUN" --repo sofffik/bench-runner --json conclusion,jobs --jq '"run '"$RUN"' conclusion " + .conclusion + " | jobs " + ([.jobs[] | .name + "=" + .conclusion] | join(", "))' | cut -c1-400
for d in "$OUT"/result-*; do echo "== $d: $(ls "$d" | tr '\n' ' ') | $(grep -c "JOB DONE" "$d/result.txt") done marker(s), $(grep -c -i "traceback\|NOT EXACT\|DOWNLOAD FAILED" "$d/result.txt") bad line(s)"; done
