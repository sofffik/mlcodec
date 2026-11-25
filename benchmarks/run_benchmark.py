#!/usr/bin/env python3
"""Offline, reproducible benchmark harness for lossless ML-tensor codecs.

Self-contained: standard library + numpy (already required by mlcodec). Optional
competitors are detected locally with importlib.util.find_spec and are skipped,
never downloaded. No tensor data is written to disk; only this script's JSON
report is written, atomically via tempfile.

Run ``python benchmarks/run_benchmark.py --help`` for options.
See benchmarks/README.md for the methodology and reproduction commands.
"""

import argparse
import copy
import datetime
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
import platform
import statistics
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

# Allow running directly from a source checkout without installing the package.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402  (needed for deterministic tensor generation)

try:
    import mlcodec as _mlcodec  # public API only; no torch import needed here
except Exception as _exc:  # pragma: no cover - only when the package is broken/missing
    _mlcodec = None
    _MLCODEC_IMPORT_ERROR = "%s: %s" % (type(_exc).__name__, _exc)
else:
    _MLCODEC_IMPORT_ERROR = None

SCHEMA = "mlcodec-benchmark/1"
MB = 1_000_000  # decimal MB, as used in the project README's MB/s figures


# ---------------------------------------------------------------------------
# Fixed cases (seeds and shapes are derived from --seed, never from the clock)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CaseSpec:
    name: str
    kind: str
    description: str
    elements: int
    seed_offset: int
    dtype: str
    uses_reference: bool
    delta_offset: Optional[int] = None


CASES: Tuple[CaseSpec, ...] = (
    CaseSpec(
        "fp32_single", "fp32_single",
        "Plain fp32 base weights (scale 0.02); no reference tensor.",
        2_000_000, 0, "float32", False,
    ),
    CaseSpec(
        "fp32_delta", "fp32_delta",
        "fp32 fine-tune of the base (x1.0003 + small noise), coded against the in-memory base.",
        2_000_000, 10, "float32", True, 11,
    ),
    CaseSpec(
        "fp16_in_fp32", "fp16_in_fp32",
        "fp16-representable values stored in fp32 containers (low mantissa bits are zero).",
        2_000_000, 20, "float32", False,
    ),
    CaseSpec(
        "fp16_single", "fp16_single",
        "True fp16 weights (2 bytes per value), stored as real float16 array.",
        4_000_000, 30, "float16", False,
    ),
    CaseSpec(
        "bf16_finetune", "bf16_finetune",
        "bf16-bit-pattern fine-tune of a base model (x1.05 + 0.002 noise), coded against the in-memory base.",
        4_000_000, 40, "bfloat16", True, 41,
    ),
)


@dataclass
class Case:
    spec: CaseSpec
    seed: int
    seed_delta: Optional[int]
    shape: Tuple[int, ...]
    target: Any                 # numpy array (or mlcodec.Bf16Array for bf16)
    ref: Any                    # same type as target, or None
    target_bytes: bytes         # prepared BEFORE any timer starts
    ref_bytes: Optional[bytes]
    ml_decode_dtype: Any        # dtype passed to mlcodec.decompress
    notes: List[str] = field(default_factory=list)

    @property
    def raw_bytes(self) -> int:
        return len(self.target_bytes)


def isolated_case(case: Case) -> Case:
    """Give each codec its own input buffers.

    Some third-party codecs operate in place on the array they are given. Without
    a copy, one competitor can change the input that later codecs are measured
    against, making the exactness column meaningless. The byte views are fresh
    copies too: ZipNN 0.5.4 writes into the bytes object it receives.
    """
    return Case(
        spec=case.spec,
        seed=case.seed,
        seed_delta=case.seed_delta,
        shape=case.shape,
        target=copy.deepcopy(case.target),
        ref=None if case.ref is None else copy.deepcopy(case.ref),
        target_bytes=bytes(bytearray(case.target_bytes)),
        ref_bytes=None if case.ref_bytes is None else bytes(bytearray(case.ref_bytes)),
        ml_decode_dtype=case.ml_decode_dtype,
        notes=list(case.notes),
    )


def build_case(spec: CaseSpec, seed: int, scale: float) -> Case:
    n = max(1, int(round(spec.elements * scale)))
    case_seed = seed + spec.seed_offset
    delta_seed = None if spec.delta_offset is None else seed + spec.delta_offset
    rng = np.random.default_rng(case_seed)
    rng_delta = None if delta_seed is None else np.random.default_rng(delta_seed)
    target: Any
    ref: Any = None
    notes: List[str] = []

    if spec.kind == "fp32_single":
        target = np.ascontiguousarray((rng.standard_normal(n) * 0.02).astype(np.float32))
        ml_decode_dtype = np.dtype("float32")

    elif spec.kind == "fp32_delta":
        base = np.ascontiguousarray((rng.standard_normal(n) * 0.02).astype(np.float32))
        noise = rng_delta.standard_normal(n).astype(np.float32)
        target = np.ascontiguousarray(
            (base * np.float32(1.0003) + noise * np.float32(1e-4)).astype(np.float32)
        )
        ref = base
        ml_decode_dtype = np.dtype("float32")

    elif spec.kind == "fp16_in_fp32":
        target = np.ascontiguousarray(rng.standard_normal(n).astype(np.float16).astype(np.float32))
        ml_decode_dtype = np.dtype("float32")
        notes.append("Values are exactly representable in fp16 but stored in fp32 containers.")

    elif spec.kind == "fp16_single":
        target = np.ascontiguousarray(rng.standard_normal(n).astype(np.float16))
        ml_decode_dtype = np.dtype("float16")

    elif spec.kind == "bf16_finetune":
        # Truncation to the high 16 bits is a deterministic bf16 bit pattern.
        base_bits = ((rng.standard_normal(n) * 0.02).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
        base_f32 = (base_bits.astype(np.uint32) << 16).view(np.float32)
        noise = rng_delta.standard_normal(n).astype(np.float32)
        new_f32 = base_f32 * np.float32(1.05) + noise * np.float32(2e-3)
        new_bits = (new_f32.view(np.uint32) >> 16).astype(np.uint16)
        if _mlcodec is not None:
            ref = _mlcodec.as_bf16(base_bits.view(np.int16))
            target = _mlcodec.as_bf16(new_bits.view(np.int16))
            notes.append("bf16 compared as an int16 bit view; torch is optional.")
        else:
            ref = np.ascontiguousarray(base_bits.view(np.int16))
            target = np.ascontiguousarray(new_bits.view(np.int16))
        # Decode as real bfloat16, then compare the raw 16-bit words.
        ml_decode_dtype = "bfloat16"

    else:  # pragma: no cover - guarded by CaseSpec definitions
        raise ValueError("unknown case kind: %s" % spec.kind)

    target_bytes = np.asarray(target).tobytes()
    ref_bytes = None if ref is None else np.asarray(ref).tobytes()
    return Case(
        spec=spec,
        seed=case_seed,
        seed_delta=delta_seed,
        shape=tuple(target.shape),
        target=target,
        ref=ref,
        target_bytes=target_bytes,
        ref_bytes=ref_bytes,
        ml_decode_dtype=ml_decode_dtype,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Codec adapters
# ---------------------------------------------------------------------------
@dataclass
class Codec:
    """A codec attempt for one case. encode/decode are absent if not runnable."""
    name: str
    status: str  # "ok" | "skipped" | "unavailable" | "error"
    encode: Optional[Callable[[], Any]] = None
    decode: Optional[Callable[[Any], Any]] = None
    notes: List[str] = field(default_factory=list)
    version: Optional[str] = None
    compressed_len: Optional[int] = None
    exact: Optional[bool] = None
    times: List[Tuple[float, float]] = field(default_factory=list)


def has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def package_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return None


def make_mlcodec(case: Case, cfg: argparse.Namespace) -> Codec:
    notes = list(case.notes)
    if _mlcodec is None:
        return Codec("mlcodec", "skipped", notes=[
            "mlcodec is not importable (%s)." % _MLCODEC_IMPORT_ERROR,
            "Install/build the package before benchmarking (no install is attempted here).",
        ])
    if case.ref is None:
        notes.append("Single tensor; no reference tensor used.")
    else:
        notes.append("Delta coded against an in-memory base tensor.")
    notes.append("mlcodec level=%d; threads=%s." % (cfg.level, cfg.threads or "package default"))

    threads = cfg.threads or None
    target = case.target
    ref = case.ref
    decode_dtype = case.ml_decode_dtype
    shape = case.shape
    module = _mlcodec

    def encode() -> Any:
        return module.compress(target, ref=ref, threads=threads, level=cfg.level)

    def decode(blob: Any) -> Any:
        out = module.decompress(blob, decode_dtype, shape, ref=ref, threads=threads)
        if case.spec.kind == "bf16_finetune" and type(out).__module__.startswith("torch"):
            import torch  # only needed when torch owns the bfloat16 view
            out = out.view(torch.int16).numpy()
        return out

    return Codec(
        "mlcodec", "ok", encode, decode, notes,
        version=getattr(module, "__version__", None) or package_version("mlcodec"),
    )


def make_zstd(case: Case, cfg: argparse.Namespace) -> Codec:
    if not has_module("zstandard"):
        return Codec("zstd", "skipped", notes=[
            "Optional competitor zstandard is not installed.",
            "Install locally with 'pip install zstandard' if you want this row; no download is performed here.",
        ])
    try:
        import zstandard  # type: ignore
    except Exception as exc:
        return Codec("zstd", "skipped", notes=["zstandard import failed: %s" % exc])

    notes = ["Generic byte codec; level=%d, threads=%s." % (cfg.zstd_level, cfg.threads or "auto")]
    if case.ref is not None:
        notes.append("Reference tensor is not used by this generic byte codec.")

    compressor = zstandard.ZstdCompressor(level=cfg.zstd_level, threads=cfg.threads or 0)
    decompressor = zstandard.ZstdDecompressor()
    data = case.target_bytes

    return Codec(
        "zstd", "ok",
        lambda: compressor.compress(data),
        lambda blob: decompressor.decompress(blob),
        notes,
        version=package_version("zstandard"),
    )


def make_zipnn(case: Case, cfg: argparse.Namespace) -> Codec:
    if not has_module("zipnn"):
        return Codec("zipnn", "skipped", notes=[
            "Optional competitor zipnn is not installed.",
            "Install locally with 'pip install zipnn' (it pulls torch/safetensors); no download is performed here.",
        ])
    try:
        import zipnn  # type: ignore
    except Exception as exc:
        return Codec("zipnn", "skipped", notes=["zipnn import failed: %s" % exc])

    zipnn_cls = getattr(zipnn, "ZipNN", None)
    if zipnn_cls is None:
        return Codec("zipnn", "skipped", notes=["zipnn has no ZipNN class; adapter needs updating."])

    kwargs: Dict[str, Any] = {
        "input_format": "byte",
        "bytearray_dtype": case.spec.dtype,
        "method": "AUTO",
        "threads": cfg.threads or 0,
    }
    if case.ref is not None:
        kwargs["delta_compressed_type"] = "byte"
    try:
        obj = zipnn_cls(**kwargs)
    except Exception as exc:
        return Codec("zipnn", "skipped", notes=["zipnn init failed: %s" % exc])

    notes = [
        "ZipNN byte mode, bytearray_dtype=%s, method=AUTO, threads=%s."
        % (case.spec.dtype, cfg.threads or "auto"),
        "Caller-side input copies are excluded; XOR/copies inside ZipNN remain in the timed call.",
        "ZipNN 0.5.4 writes into the input buffer; private copies are prepared before timing.",
    ]
    try:
        enc_params = inspect.signature(obj.compress).parameters
        dec_params = inspect.signature(obj.decompress).parameters
    except (TypeError, ValueError):
        enc_params = dec_params = None  # C-extension without introspectable signature
    if case.ref is not None and enc_params is not None and dec_params is not None:
        if "delta_second_data" not in enc_params or "delta_second_data" not in dec_params:
            return Codec("zipnn", "skipped", notes=[
                "This ZipNN version has no delta_second_data argument; delta row skipped."
            ])
    if case.ref is not None:
        notes.append("ZipNN XOR delta against the base buffer is enabled.")

    # ZipNN 0.5.4 mutates the bytes object it is given. Give it a private buffer
    # per call, prepared outside the timed region, so it cannot corrupt other
    # codecs or its own later repetitions. Python's bytes(b) returns b itself,
    # so go through bytearray to force a real copy.
    warmup = int(getattr(cfg, "warmup", 1))
    repetitions = int(getattr(cfg, "repetitions", 3))
    n_buf = 2 * (warmup + repetitions) + 2
    data_bufs = [bytes(bytearray(case.target_bytes)) for _ in range(n_buf)]
    ref_bufs = (None if case.ref_bytes is None else
                [bytes(bytearray(case.ref_bytes)) for _ in range(n_buf)])
    cursor = {"n": 0}

    def next_input() -> Tuple[Any, Any]:
        i = cursor["n"]
        cursor["n"] += 1
        ref_buf = None if ref_bufs is None else ref_bufs[i]
        return data_bufs[i], ref_buf

    if ref_bufs is None:
        def encode() -> Any:
            data, _ = next_input()
            return obj.compress(data)

        def decode(blob: Any) -> Any:
            return obj.decompress(blob)
    else:
        def encode() -> Any:  # type: ignore[no-redef]
            data, ref = next_input()
            return obj.compress(data, delta_second_data=ref)

        def decode(blob: Any) -> Any:  # type: ignore[no-redef]
            _, ref = next_input()
            return obj.decompress(blob, delta_second_data=ref)

    return Codec("zipnn", "ok", encode, decode, notes, version=package_version("zipnn"))


def placeholder(name: str, install_note: str) -> Codec:
    return Codec(
        name, "unavailable",
        notes=[install_note, "No encode/decode was attempted; add an adapter in run_benchmark.py."],
    )


PLACEHOLDERS: Tuple[Tuple[str, str], ...] = (
    (
        "openzl",
        "OpenZL does not currently ship a stable Python codec API/wheel. Install it from "
        "upstream when available, then add an adapter here (see benchmarks/README.md).",
    ),
    (
        "fm_delta_ulpack",
        "FM-Delta / ULPack are research implementations without a maintained PyPI package "
        "or stable API. Add a local adapter plus install instructions here; not auto-detected.",
    ),
)


def build_codecs(case: Case, cfg: argparse.Namespace) -> List[Codec]:
    codecs = [
        make_mlcodec(isolated_case(case), cfg),
        make_zstd(isolated_case(case), cfg),
        make_zipnn(isolated_case(case), cfg),
    ]
    codecs.extend(placeholder(name, note) for name, note in PLACEHOLDERS)
    return codecs


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------
def as_bytes(value: Any) -> bytes:
    """Convert a decoded result to bytes OUTSIDE the timed region."""
    if isinstance(value, bytes):
        return value
    if isinstance(value, (bytearray, memoryview)):
        return bytes(value)
    if hasattr(value, "tobytes"):  # numpy arrays, including Bf16Array
        return value.tobytes()
    return bytes(value)


def stats(values: List[float]) -> Dict[str, float]:
    return {
        "median": round(statistics.median(values), 6),
        "best": round(min(values), 6),
    }


def rate(raw_bytes: int, seconds: Dict[str, float]) -> Dict[str, float]:
    raw_mb = raw_bytes / MB
    return {
        "median": round(raw_mb / seconds["median"], 2) if seconds["median"] > 0 else None,
        "best": round(raw_mb / seconds["best"], 2) if seconds["best"] > 0 else None,
    }


def result(codec: Codec, cfg: argparse.Namespace, raw_bytes: int) -> Dict[str, Any]:
    notes = list(codec.notes)
    if codec.status != "ok":
        return {
            "status": codec.status, "size_ratio": None,
            "bytes": {"raw": raw_bytes, "compressed": None},
            "encode_mb_per_s": None, "decode_mb_per_s": None, "seconds": None,
            "exact": None, "repetitions": 0, "version": codec.version, "notes": notes,
        }

    enc = [t[0] for t in codec.times]
    dec = [t[1] for t in codec.times]
    totals = [a + b for a, b in codec.times]
    enc_s, dec_s, total_s = stats(enc), stats(dec), stats(totals)
    if codec.exact is False:
        notes.append("Decoded bytes differ from the source bytes; exactness failed.")
    if codec.compressed_len is None:
        raise RuntimeError("missing compressed length for %s" % codec.name)
    return {
        "status": "ok",
        "size_ratio": round(codec.compressed_len / raw_bytes, 6) if raw_bytes else None,
        "bytes": {"raw": raw_bytes, "compressed": codec.compressed_len},
        "encode_mb_per_s": rate(raw_bytes, enc_s),
        "decode_mb_per_s": rate(raw_bytes, dec_s),
        "seconds": {"encode": enc_s, "decode": dec_s, "total": total_s},
        "exact": bool(codec.exact),
        "repetitions": len(codec.times),
        "version": codec.version,
        "notes": notes,
    }


def warm_up(codec: Codec, case: Case, cfg: argparse.Namespace) -> None:
    """Untimed correctness/support probe. Failures become 'error', not crashes."""
    if codec.status != "ok" or codec.encode is None or codec.decode is None:
        return
    try:
        for _ in range(cfg.warmup):
            blob = codec.encode()
            out = codec.decode(blob)
        codec.compressed_len = len(blob)
        codec.exact = as_bytes(out) == case.target_bytes
    except Exception as exc:
        codec.status = "error"
        codec.encode = None
        codec.decode = None
        codec.notes.append("Warm-up failed (%s: %s); row skipped." % (type(exc).__name__, exc))


def run_case(spec: CaseSpec, cfg: argparse.Namespace) -> Dict[str, Any]:
    case = build_case(spec, cfg.seed, cfg.scale)
    codecs = build_codecs(case, cfg)
    for codec in codecs:
        warm_up(codec, case, cfg)

    active = [c for c in codecs if c.status == "ok"]
    # Interleave A/B: reverse codec order on every odd repetition.
    for rep in range(cfg.repetitions):
        order = active if rep % 2 == 0 else list(reversed(active))
        for codec in order:
            assert codec.encode is not None and codec.decode is not None
            t0 = time.perf_counter()
            blob = codec.encode()
            t1 = time.perf_counter()
            out = codec.decode(blob)
            t2 = time.perf_counter()
            codec.times.append((t1 - t0, t2 - t1))
            # Outside the timed region:
            if len(blob) != codec.compressed_len:
                codec.notes.append("Compressed size varied across repetitions.")
            if as_bytes(out) != case.target_bytes:
                codec.exact = False

    digest = "blake2b:" + hashlib.blake2b(case.target_bytes, digest_size=16).hexdigest()
    return {
        "name": spec.name,
        "description": spec.description,
        "kind": spec.kind,
        "shape": list(case.shape),
        "dtype": spec.dtype,
        "elements": case.shape[0],
        "seed": case.seed,
        "seed_delta": case.seed_delta,
        "raw_bytes": case.raw_bytes,
        "uses_reference": spec.uses_reference,
        "input_digest": digest,
        "notes": case.notes,
        "codecs": {c.name: result(c, cfg, case.raw_bytes) for c in codecs},
    }


# ---------------------------------------------------------------------------
# Environment / report / CLI
# ---------------------------------------------------------------------------
def cpu_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "logical_cores": os.cpu_count(),
        "model": platform.processor() or None,
        "source": "platform.processor()",
    }
    try:
        if os.path.exists("/proc/cpuinfo"):
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    if line.lower().startswith("model name"):
                        info["model"] = line.split(":", 1)[1].strip()
                        info["source"] = "/proc/cpuinfo"
                        break
    except OSError:
        pass
    return info


def environment(cfg: argparse.Namespace) -> Dict[str, Any]:
    watched = (
        "PYTHONHASHSEED", "PYTHONUTF8", "FDL4_LIB_DIR",
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    )
    names = (
        "mlcodec", "numpy", "zstandard", "zipnn", "torch", "safetensors",
        "openzl", "fm_delta", "ulpack",
    )
    packages = {name: package_version(name) for name in names}
    if _mlcodec is not None:
        packages["mlcodec"] = getattr(_mlcodec, "__version__", None) or packages["mlcodec"]
    return {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "platform": {
            "platform": platform.platform(),
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
        },
        "cpu": cpu_info(),
        "packages": packages,
        "environment_variables": {k: os.environ[k] for k in watched if k in os.environ},
        "argv": sys.argv[:],
        "script": os.path.abspath(__file__),
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline bit-exact benchmark for mlcodec and optional competitors."
    )
    parser.add_argument("--repetitions", "--reps", dest="repetitions", type=int, default=3,
                        help="measured repetitions per case/codec (default: 3)")
    parser.add_argument("--warmup", type=int, default=1,
                        help="untimed encode/decode probe count per codec, >=1 (default: 1)")
    parser.add_argument("--threads", type=int, default=4,
                        help="codec threads; 0 means library default (default: 4)")
    parser.add_argument("--level", type=int, choices=(0, 1), default=0,
                        help="mlcodec profile: 0 fast, 1 compact (default: 0)")
    parser.add_argument("--zstd-level", type=int, default=3,
                        help="zstandard compression level (default: 3)")
    parser.add_argument("--scale", type=float, default=1.0,
                        help="multiply default element counts (default: 1.0)")
    parser.add_argument("--seed", type=int, default=20261124,
                        help="base seed; per-case seeds are derived from it (default: 20261124)")
    parser.add_argument("--cases", nargs="+", choices=[c.name for c in CASES],
                        default=[c.name for c in CASES], help="case names to run (default: all)")
    parser.add_argument("--output", default=None,
                        help="JSON output path (default: benchmarks/results/benchmark_<UTC>.json)")
    parser.add_argument("--json-stdout", action="store_true",
                        help="print the full JSON report to stdout instead of a table")
    args = parser.parse_args(argv)
    if args.repetitions < 1:
        parser.error("--repetitions must be >= 1")
    if args.warmup < 1:
        parser.error("--warmup must be >= 1")
    if args.scale <= 0:
        parser.error("--scale must be > 0")
    return args


def write_report(report: Dict[str, Any], path: str) -> None:
    out_dir = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".benchmark-", suffix=".json.tmp", dir=out_dir, text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, sort_keys=False)
            handle.write("\n")
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def print_summary(report: Dict[str, Any], path: str) -> None:
    print("Wrote %s" % path)
    for case in report["cases"]:
        print("[%s] raw=%d B, exact shape=%s, seed=%s" % (
            case["name"], case["raw_bytes"], case["shape"], case["seed"]))
        for name, row in case["codecs"].items():
            if row["status"] == "ok":
                print("  %-16s ratio=%7.4f  enc=%9.1f MB/s  dec=%9.1f MB/s  exact=%s" % (
                    name, row["size_ratio"] or 0.0,
                    (row["encode_mb_per_s"] or {}).get("median") or 0.0,
                    (row["decode_mb_per_s"] or {}).get("median") or 0.0,
                    row["exact"],
                ))
            else:
                print("  %-16s %s: %s" % (name, row["status"], row["notes"][0] if row["notes"] else ""))


def main(argv: Optional[List[str]] = None) -> int:
    cfg = parse_args(argv)
    if cfg.output is None:
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        cfg.output = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results",
                                  "benchmark_%s.json" % stamp)

    selected = [c for c in CASES if c.name in cfg.cases]
    report: Dict[str, Any] = {
        "schema": SCHEMA,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
        "environment": environment(cfg),
        "configuration": {
            "repetitions": cfg.repetitions,
            "warmup": cfg.warmup,
            "threads": cfg.threads,
            "mlcodec_level": cfg.level,
            "zstd_level": cfg.zstd_level,
            "scale": cfg.scale,
            "base_seed": cfg.seed,
            "cases": [c.name for c in selected],
            "interleave": "codec order is reversed on odd repetitions",
            "timing": "time.perf_counter around exactly one compress call and one decompress call",
            "mb_definition": "1 MB = 1,000,000 bytes",
            "input_preparation": "tensors and their byte views are built before timing; no tensor files are written",
        },
        "cases": [run_case(spec, cfg) for spec in selected],
        "notes": [
            "No network access: optional codecs are detected with importlib and skipped when absent.",
            "Synthetic tensors are not a substitute for real checkpoints; see benchmarks/README.md.",
            "Caller-side input copies (e.g. array.tobytes()) are outside the timed region.",
            "Median and best are computed from per-repetition seconds; throughput is derived from those seconds.",
        ],
    }
    write_report(report, cfg.output)
    if cfg.json_stdout:
        with open(cfg.output, "r", encoding="utf-8") as handle:
            sys.stdout.write(handle.read())
    else:
        print_summary(report, cfg.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
