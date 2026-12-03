#!/usr/bin/env bash
# Build the payload folder for the bench-runner workflow codec.yml. usage: pack.sh <repo root> <out folder>
# The package source in the payload is the tree of PKG_REF (default: the pinned commit of branch rules-c, which has
# the C front end of mlcodec.rules) with THIS checkout's integer coder laid over it: src_c/fdli.c, mlcodec/ints.py,
# tests/test_ints.py. PKG_REF=HEAD packs this branch alone.
set -e
ROOT=$1; OUT=$2; REF=${PKG_REF:-0d1e5bb027d07f45193f73efda6e8e470d56945a}
rm -rf "$OUT"; mkdir -p "$OUT/src"
S=$ROOT/research/intcoder/speed
cp "$S"/runner/run_codec.sh "$S"/*.py "$S"/*.sh "$S"/fdli_base.c "$OUT"/
git -C "$ROOT" archive "$REF" pyproject.toml setup.py build_lib.py README.md mlcodec src_c tests | tar -x -C "$OUT/src"
cp "$ROOT"/src_c/fdli.c "$OUT/src/src_c/"; cp "$ROOT"/mlcodec/ints.py "$OUT/src/mlcodec/"; cp "$ROOT"/tests/test_ints.py "$OUT/src/tests/"
for f in $EXTRA_TESTS; do cp "$ROOT/$f" "$OUT/src/tests/"; done
# the archive is named by a relative path: tar reads "C:" in a name as a remote host
(cd "$OUT" && tar -czf mlcodec_src.tar.gz --exclude='__pycache__' --exclude='_lib' -C src . && rm -rf src)
echo "package tree: $REF + integer coder of $(git -C "$ROOT" rev-parse --short HEAD)$(git -C "$ROOT" diff --quiet -- src_c/fdli.c mlcodec/ints.py || echo ' + uncommitted edits')" > "$OUT/payload_note.txt"
ls -la "$OUT" | tail -n +2 | awk '{print $5, $9}'
