#!/usr/bin/env bash
# Dispatch rule jobs on the free runner. usage: launch.sh '[0,1,2]'
# Packs the payload from this checkout, encrypts it with the key the bench-runner secret holds (the key file ends in
# CR LF: it is trimmed, and the trimmed key is first proved against the payload of the main branch), commits it to the
# branch rules-c of a private clone of bench-runner and starts workflow codec.yml on that branch.
# DRY=1: everything up to the local commit, no push and no dispatch (the plumbing check of this script).
# Needs: RUNNER_CLONE (a clone of sofffik/bench-runner on branch rules-c), KEYFILE. Run smoke.sh first.
set -e
JOBS=${1:?job list}; ROOT=$(cd "$(dirname "$0")/../../.." && (pwd -W 2>/dev/null || pwd))
CL=${RUNNER_CLONE:-/c/tmp/bench-runner-rules}; KEYFILE=${KEYFILE:-/c/tmp/ckpt-pub/key.txt}
export KEY=$(tr -d '\r\n' < "$KEYFILE"); [ ${#KEY} -eq 64 ] || { echo "key is not 64 characters"; exit 1; }
cd "$CL"; [ "$(git rev-parse --abbrev-ref HEAD)" = "rules-c" ] || { echo "clone is not on branch rules-c"; exit 1; }
git fetch -q origin main
git show origin/main:payload_codec.enc > "$TEMP/main_payload.enc"
openssl enc -d -aes-256-cbc -pbkdf2 -pass env:KEY -in "$TEMP/main_payload.enc" 2>/dev/null | gzip -t 2>/dev/null || { echo "the key does not open the main branch's payload: stop"; exit 1; }
bash "$ROOT/research/rules_c/runner/pack.sh" "$ROOT" "$TEMP/rules_payload" > /dev/null
(cd "$TEMP/rules_payload" && tar -czf - .) | openssl enc -aes-256-cbc -pbkdf2 -pass env:KEY -out payload_codec.enc
openssl enc -d -aes-256-cbc -pbkdf2 -pass env:KEY -in payload_codec.enc | tar -tz | grep -c . | xargs echo "payload files:"
git add payload_codec.enc; git -c user.name=sofffik -c user.email=sofffik@users.noreply.github.com commit -q -m "payload" || true
if [ -n "$DRY" ]; then echo "DRY: payload committed locally as $(git rev-parse --short HEAD); nothing pushed, nothing dispatched"; exit 0; fi
git push -q origin rules-c
gh workflow run codec.yml --repo sofffik/bench-runner --ref rules-c -f mode=rules -f jobs="$JOBS"
for i in 1 2 3 4 5 6; do RID=$(gh run list --repo sofffik/bench-runner --workflow codec.yml --branch rules-c --limit 1 --json databaseId,createdAt,status --jq '.[0] | (.databaseId|tostring) + " " + .createdAt + " " + .status'); [ -n "$RID" ] && break; done
echo "dispatched jobs $JOBS at $(date -u +%H:%M:%SZ): run $RID (payload from $(git -C "$ROOT" rev-parse --short HEAD))"
