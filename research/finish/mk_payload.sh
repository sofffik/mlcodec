#!/usr/bin/env bash
# Builds the encrypted payload of the "finish" branch of sofffik/bench-runner from this working tree and checks it
# against the key the runners hold. usage: mk_payload.sh <bench-runner clone>   (then commit and push branch finish there)
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"; BR=${1:-/c/tmp/bench-runner-finish}
KEY=$(tr -d '\r\n' < /c/tmp/ckpt-pub/key.txt); export KEY                      # key.txt ends in CR LF: never -pass file:
[ ${#KEY} -eq 64 ] || { echo "key is ${#KEY} characters, expected 64"; exit 1; }
# the check of the check: the key must open a payload the runners are known to open (main's)
git -C "$BR" show origin/main:payload_codec.enc | openssl enc -d -aes-256-cbc -pbkdf2 -pass env:KEY | tar -tz > /dev/null || { echo "key does not open main's payload"; exit 1; }
P=$(mktemp -d); trap 'rm -rf "$P"' EXIT
( cd "$ROOT" && git ls-files -z -- pyproject.toml setup.py build_lib.py README.md mlcodec src_c tests | tar --null -T - -czf "$P/mlcodec_src.tar.gz" )
cp "$HERE"/run_codec.sh "$HERE"/run.sh "$HERE"/xplat_digest.py "$HERE"/*_job.py "$P"/
for f in "$ROOT"/research/decode_speed/*_job.py "$ROOT"/research/decode_speed/*.c; do [ -e "$f" ] && cp "$f" "$P"/; done
for f in "$HERE"/recsys/rec_job.py"$HERE"/ulpack/ulp.c "$HERE"/ulpack/ulp.py; do [ -e "$f" ] && cp "$f" "$P"/; done
for f in "$P"/*.sh "$P"/*.py; do tr -d '\015' < "$f" > "$f.lf" && mv "$f.lf" "$f"; done     # no CR may reach the runners
for f in "$HERE"/payload_extra/*; do [ -e "$f" ] && cp -r "$f" "$P"/; done
bash -n "$P/run_codec.sh"; for f in "$P"/*.py; do python -m py_compile "$f"; done; rm -rf "$P/__pycache__"
tar -czf - -C "$P" . | openssl enc -aes-256-cbc -pbkdf2 -pass env:KEY -out "$BR/payload_codec.enc"
openssl enc -d -aes-256-cbc -pbkdf2 -pass env:KEY -in "$BR/payload_codec.enc" | tar -tz | tr '\n' ' '; echo
cp "$BR/payload_codec.enc" "$BR/payload.enc"                                    # the same payload for the four-platform workflow (bench.yml runs run.sh)
echo "payload $(stat -c %s "$BR/payload_codec.enc") bytes"
