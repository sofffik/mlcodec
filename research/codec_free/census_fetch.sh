#!/usr/bin/env bash
# wait for a run of sofffik/bench-runner, download its encrypted results and unpack them. usage: census_fetch.sh <run id> <out dir>
RUN=$1; OUT=$2; mkdir -p "$OUT"; KEY=$(tr -d '\r\n' < /c/tmp/ckpt-pub/key.txt); export KEY
until [ "$(gh run view "$RUN" -R sofffik/bench-runner --json status -q .status 2>/dev/null)" = "completed" ]; do sleep 60; done
echo "run $RUN: $(gh run view "$RUN" -R sofffik/bench-runner --json conclusion,jobs -q '.conclusion + " | jobs: " + ([.jobs[].conclusion] | join(","))')"
rm -rf "$OUT/enc"; gh run download "$RUN" -R sofffik/bench-runner -D "$OUT/enc" > /dev/null 2>&1
for d in "$OUT"/enc/result-*; do
  n=${d##*result-}; mkdir -p "$OUT/r$n"
  openssl enc -d -aes-256-cbc -pbkdf2 -pass env:KEY -in "$d/result-$n.enc" | tar -xz -C "$OUT/r$n" && echo "job $n: $(ls "$OUT/r$n" | tr '\n' ' ')"
done
