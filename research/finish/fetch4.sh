#!/usr/bin/env bash
# wait for a four-platform run (bench.yml) and decrypt its text results. usage: fetch4.sh <run id> <out dir>
RUN=$1; OUT=$2; mkdir -p "$OUT"; KEY=$(tr -d '\r\n' < /c/tmp/ckpt-pub/key.txt); export KEY
until [ "$(gh run view "$RUN" -R sofffik/bench-runner --json status -q .status 2>/dev/null)" = "completed" ]; do sleep 60; done
echo "run $RUN: $(gh run view "$RUN" -R sofffik/bench-runner --json conclusion,jobs -q '.conclusion + " | jobs: " + ([.jobs[].conclusion] | join(","))')"
E=$(mktemp -d); gh run download "$RUN" -R sofffik/bench-runner -D "$E" > /dev/null 2>&1
for d in "$E"/result-*; do n=${d##*result-}; openssl enc -d -aes-256-cbc -pbkdf2 -pass env:KEY -in "$d/result-$n.enc" -out "$OUT/result-$n.txt" && echo "$n: $(wc -l < "$OUT/result-$n.txt") lines"; done
rm -rf "$E"
