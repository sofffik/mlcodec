#!/usr/bin/env bash
# Build the payload folder for the bench-runner workflow codec.yml. usage: pack.sh <repo root> <out folder>
# The folder then holds exactly what the runner unpacks into w/: run_codec.sh, the job scripts, the package source.
set -e
ROOT=$1; OUT=$2; rm -rf "$OUT"; mkdir -p "$OUT"
cp "$ROOT"/research/rules_c/runner/run_codec.sh "$ROOT"/research/rules_c/runner/openzl_job.sh "$ROOT"/research/rules_c/runner/trace_dump.py "$ROOT"/research/rules_c/rules_job.py "$ROOT"/research/rules_c/bench_common.py "$OUT"/
cp "$ROOT"/research/chgraph/chg.c "$ROOT"/research/chgraph/dcxa_core.h "$ROOT"/research/chgraph/chg_job.py "$OUT"/
cp "$ROOT"/research/depthpwc/pwc.c "$ROOT"/research/depthpwc/depth_job.py "$OUT"/
cp "$ROOT"/research/catxf/catxf_job.py "$ROOT"/research/catxf/build_fk.sh "$OUT"/
# the archive is named by a relative path: tar reads "C:" in a name as a remote host
(cd "$OUT" && tar -czf mlcodec_src.tar.gz --exclude='__pycache__' --exclude='_lib' -C "$ROOT" pyproject.toml setup.py build_lib.py README.md mlcodec src_c tests/test_rules.py tests/test_rules_c.py tests/test_rules_damage.py tests/test_ints.py tests/ref_rules.py)
ls -la "$OUT" | tail -n +2 | awk '{print $5, $9}'
