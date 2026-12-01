#!/usr/bin/env bash
# usage: fetch_id.sh <run id> <tag>   waits for that run (retrying through network errors), downloads and decrypts the results
cd /c/tmp/ckpt-pub; export GH_TOKEN=$(printf 'protocol=https\nhost=github.com\n\n' | git credential fill 2>/dev/null | sed -n 's/^password=//p')
for i in $(seq 1 400); do
  st=$(gh run view $1 --repo sofffik/bench-runner --json status --jq .status 2>/dev/null)
  [ "$st" = "completed" ] && break
  gh run watch $1 --repo sofffik/bench-runner --interval 30 > /dev/null 2>&1
done
echo "run $1: $st"
for i in 1 2 3 4 5 6; do rm -rf art_$2 && mkdir art_$2 && gh run download $1 --repo sofffik/bench-runner --dir art_$2 > dl.log 2>&1; ls art_$2/*/*.enc > /dev/null 2>&1 && break; done
tail -1 dl.log
for f in art_$2/*/*.enc; do [ -f "$f" ] || continue; n=$(basename $f .enc); KEY=$(cat key.txt) openssl enc -d -aes-256-cbc -pbkdf2 -pass env:KEY -in "$f" > results/$2_$n.txt; echo "decrypted $n: $(wc -l < results/$2_$n.txt) lines"; done
