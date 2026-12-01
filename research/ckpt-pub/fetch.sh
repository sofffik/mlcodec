#!/usr/bin/env bash
# usage: fetch.sh "<commit title>" <tag>   waits for that run on the public runner, downloads and decrypts the results
cd /c/tmp/ckpt-pub; export GH_TOKEN=$(printf 'protocol=https\nhost=github.com\n\n' | git credential fill 2>/dev/null | sed -n 's/^password=//p')
for i in $(seq 1 40); do RID=$(gh run list --repo sofffik/bench-runner --limit 1 --json databaseId,displayTitle --jq ".[0] | select(.displayTitle==\"$1\") | .databaseId"); [ -n "$RID" ] && break; gh api rate_limit > /dev/null; done
echo "run $RID"; gh run watch $RID --repo sofffik/bench-runner --interval 30 > /dev/null 2>&1
rm -rf art_$2 && mkdir art_$2 && gh run download $RID --repo sofffik/bench-runner --dir art_$2 2>&1 | tail -2
for f in art_$2/*/*.enc; do n=$(basename $f .enc); KEY=$(cat key.txt) openssl enc -d -aes-256-cbc -pbkdf2 -pass env:KEY -in "$f" > results/$2_$n.txt; echo "=========== $n"; grep -v "FutureWarning\|warnings.warn" results/$2_$n.txt | cut -c1-230; done
