#!/usr/bin/env bash
# Dispatch integer-coder jobs on the free runner. usage: launch.sh '[1,2,3]'
# Packs the payload from this checkout, encrypts it with the key the bench-runner secret holds (the key file ends in
# CR LF: it is trimmed, and the trimmed key is first proved against the payload of the main branch), commits it to the
# branch ints-speed of a private clone of bench-runner and starts workflow codec.yml on that branch.
# DRY=1: everything up to the local commit, no push and no dispatch (the plumbing check of this script).
# Needs: RUNNER_CLONE (a clone of sofffik/bench-runner on branch ints-speed), KEYFILE. Run smoke.sh first.
set -e
JOBS=${1:?job list}; ROOT=$(cd "$(dirname "$0")/../../../.." && (pwd -W 2>/dev/null || pwd))
CL=${RUNNER_CLONE:-/c/tmp/bench-runner-ints}; KEYFILE=${KEYFILE:-/c/tmp/ckpt-pub/key.txt}
export KEY=$(tr -d '\r\n' < "$KEYFILE"); [ ${#KEY} -eq 64 ] || { echo "key is not 64 characters"; exit 1; }
cd "$CL"; [ "$(git rev-parse --abbrev-ref HEAD)" = "ints-speed" ] || { echo "clone is not on branch ints-speed"; exit 1; }
git fetch -q origin main
git show origin/main:payload_codec.enc > "$TEMP/ints_main_payload.enc"
openssl enc -d -aes-256-cbc -pbkdf2 -pass env:KEY -in "$TEMP/ints_main_payload.enc" 2>/dev/null | gzip -t 2>/dev/null || { echo "the key does not open the main branch's payload: stop"; exit 1; }
rm -f "$TEMP/ints_main_payload.enc"
bash "$ROOT/research/intcoder/speed/runner/pack.sh" "$ROOT" "$TEMP/ints_payload" > /dev/null
(cd "$TEMP/ints_payload" && tar -czf - .) | openssl enc -aes-256-cbc -pbkdf2 -pass env:KEY -out payload_codec.enc
openssl enc -d -aes-256-cbc -pbkdf2 -pass env:KEY -in payload_codec.enc | tar -tz | grep -c . | xargs echo "payload files:"
rm -rf "$TEMP/ints_payload"
git add payload_codec.enc; git -c user.name=sofffik -c user.email=sofffik@users.noreply.github.com commit -q -m "payload" || true
if [ -n "$DRY" ]; then echo "DRY: payload committed locally as $(git rev-parse --short HEAD); nothing pushed, nothing dispatched"; exit 0; fi
git push -q origin ints-speed
URL=$(gh workflow run codec.yml --repo sofffik/bench-runner --ref ints-speed -f mode=ints -f jobs="$JOBS" -f runner="${RUNS_ON:-ubuntu-latest}" 2>&1 | grep -o "https://github.com/[^ ]*actions/runs/[0-9]*" | tail -1)
echo "dispatched jobs $JOBS at $(date -u +%H:%M:%SZ): run ${URL##*/} (payload from $(git -C "$ROOT" rev-parse --short HEAD))"
