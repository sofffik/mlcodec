#!/usr/bin/env python3
"""Interleaved A/B for decoder-only switches in src_c/fdl4_tpl.h.

Builds variants from one source file (for example ``-DREAD8=0/1/2`` or
``-DSHORT8=0/1``), runs the bundled fdl4 self-test on the same input, and
records decode speed, compressed byte count and a hash of the compressed
bytes. A variant is only useful if the code hash is identical and every run
says BIT-EXACT.

The script does not modify the source tree. It compiles into a temporary
directory and writes only its JSON report.
"""

import argparse
import datetime
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def file_digest(path: str) -> str:
    h = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return "blake2b:" + h.hexdigest()


def compiler_version(compiler: str) -> str:
    try:
        out = subprocess.run([compiler, "--version"], capture_output=True, text=True, check=True)
        return (out.stdout or out.stderr).splitlines()[0].strip()
    except Exception as exc:
        return "unavailable: %s" % exc


def compile_variant(compiler: str, source: str, variant: int, build_dir: str,
                    switch: str) -> str:
    exe = os.path.join(build_dir, "fdl4_%s%d" % (switch.lower(), variant))
    cmd = [
        compiler, "-O3", "-pthread", "-DFDL4_MAIN", "-D%s=%d" % (switch, variant),
        "-o", exe, source,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError("compile failed for %s=%d: %s\n%s" % (
            switch, variant, " ".join(cmd), proc.stderr.strip()))
    return exe


def parse_self_test(output: str) -> Dict[str, Any]:
    if "BIT-EXACT" not in output:
        raise RuntimeError("self-test was not bit-exact: %s" % output.strip()[:400])
    values: Dict[str, str] = {}
    for token in output.split():
        if "=" in token:
            key, value = token.split("=", 1)
            values[key] = value
    required = ("bytes", "pct", "enc_MBps", "dec_MBps", "code_hash")
    missing = [key for key in required if key not in values]
    if missing:
        raise RuntimeError("self-test output missing %s: %s" % (missing, output.strip()[:400]))
    return {
        "bytes": int(values["bytes"]),
        "pct": float(values["pct"]),
        "encode_mb_per_s": float(values["enc_MBps"]),
        "decode_mb_per_s": float(values["dec_MBps"]),
        "code_hash": values["code_hash"],
    }


def run_variant(exe: str, args: argparse.Namespace, threads: int) -> Dict[str, Any]:
    cmd = [
        exe, str(args.width), args.target, args.ref,
        str(threads), str(args.reps), str(args.level),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError("self-test failed (%d): %s\n%s" % (
            proc.returncode, " ".join(cmd), (proc.stdout + proc.stderr).strip()[:400]))
    result = parse_self_test(proc.stdout)
    result["ns_per_value"] = round(1000.0 * (args.width / 8.0) / result["decode_mb_per_s"], 4)
    return result


def summarise(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    dec = [row["decode_mb_per_s"] for row in samples]
    enc = [row["encode_mb_per_s"] for row in samples]
    ns = [row["ns_per_value"] for row in samples]
    return {
        "launches": len(samples),
        "decode_mb_per_s": {
            "median": round(statistics.median(dec), 1),
            "min": round(min(dec), 1),
            "best": round(max(dec), 1),
        },
        "encode_mb_per_s": {
            "median": round(statistics.median(enc), 1),
            "min": round(min(enc), 1),
            "best": round(max(enc), 1),
        },
        "ns_per_value": {
            "median": round(statistics.median(ns), 4),
            "best": round(min(ns), 4),
        },
        "samples": samples,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=os.path.join(ROOT, "src_c", "fdl4.c"))
    parser.add_argument("--target", required=True, help="Raw tensor file (e.g. x_t16.bin).")
    parser.add_argument("--ref", default="-", help="Raw reference file, or '-' for single decode.")
    parser.add_argument("--width", type=int, choices=(16, 32), default=16)
    parser.add_argument("--level", type=int, default=2, help="fdl4 level; 2 is turbo for 16-bit data.")
    parser.add_argument("--compiler", default=os.environ.get("CC", "cc"))
    parser.add_argument("--switch", default="READ8", choices=("READ8", "SHORT8"),
                        help="decoder-only compile-time switch under test")
    parser.add_argument("--variants", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--launches", type=int, default=5)
    parser.add_argument("--reps", type=int, default=20, help="Best-of-N reps inside each self-test launch.")
    parser.add_argument("--output", default=os.path.join(ROOT, "benchmarks", "results", "decode-ab.json"))
    args = parser.parse_args()

    if not os.path.isfile(args.source):
        parser.error("source not found: %s" % args.source)
    if not os.path.isfile(args.target) and args.target != "-":
        parser.error("target not found: %s" % args.target)
    if args.ref != "-" and not os.path.isfile(args.ref):
        parser.error("reference not found: %s" % args.ref)
    if args.launches < 1 or args.reps < 1:
        parser.error("--launches and --reps must be >= 1")

    with tempfile.TemporaryDirectory(prefix="mlcodec-read-ab-") as build:
        exes = {v: compile_variant(args.compiler, args.source, v, build, args.switch)
                for v in args.variants}
        report: Dict[str, Any] = {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "purpose": "Decoder-only A/B of the %s switch; no bitstream change is allowed." % args.switch,
            "environment": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "compiler": args.compiler,
                "compiler_version": compiler_version(args.compiler),
                "python": sys.version.split()[0],
            },
            "inputs": {
                "source": os.path.abspath(args.source),
                "source_digest": file_digest(args.source),
                "target": os.path.abspath(args.target),
                "target_digest": file_digest(args.target),
                "ref": args.ref,
                "ref_digest": file_digest(args.ref) if args.ref != "-" else None,
                "width": args.width,
                "level": args.level,
            },
            "method": {
                "switch": args.switch,
                "launches_per_threads": args.launches,
                "best_of_reps": args.reps,
                "order": "alternating/reversed per launch",
            },
            "results": {},
        }

        for threads in args.threads:
            samples: Dict[int, List[Dict[str, Any]]] = {v: [] for v in args.variants}
            for launch in range(args.launches):
                order = list(args.variants) if launch % 2 == 0 else list(reversed(args.variants))
                for variant in order:
                    samples[variant].append(run_variant(exes[variant], args, threads))
            block: Dict[str, Any] = {
                "threads": threads,
                "variants": {str(v): summarise(samples[v]) for v in args.variants},
            }
            first = samples[args.variants[0]][0]
            block["identical_code"] = all(
                row["bytes"] == first["bytes"]
                and abs(row["pct"] - first["pct"]) < 1e-9
                and row["code_hash"] == first["code_hash"]
                for rows in samples.values() for row in rows
            )
            block["reference_code"] = {
                "bytes": first["bytes"], "pct": first["pct"], "code_hash": first["code_hash"],
            }
            report["results"][str(threads)] = block

    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".decode-ab-", dir=out_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")
        os.replace(tmp_path, args.output)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise

    print("Wrote %s" % args.output)
    for threads, block in report["results"].items():
        print("[%s thread(s)] identical_code=%s code_hash=%s" % (
            threads, block["identical_code"], block["reference_code"]["code_hash"]))
        for name, row in block["variants"].items():
            print("  %s=%-2s dec median=%8.1f best=%8.1f MB/s  ns/value=%s" % (
                args.switch, name, row["decode_mb_per_s"]["median"],
                row["decode_mb_per_s"]["best"], row["ns_per_value"]["median"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
