#!/usr/bin/env python3
"""Benchmark mlcodec on real checkpoints and realistic optimizer states.

This complements run_benchmark.py (single synthetic tensors). It measures:

* real .safetensors files, single and delta against a base file;
* local torch .pt checkpoints loaded with weights_only=True, delta against a base
  checkpoint so different epoch spacings can be compared;
* generated Adam-like optimizer states derived from a real model, with a
  configurable simulated checkpoint spacing.

No network access. Optional zstd and zipnn are detected locally and skipped if
absent. All codecs must round-trip bit-exactly; a mismatch is reported, not hidden.

Example:
    python benchmarks/run_checkpoint_benchmark.py \
        --discover C:\\tmp\\industry\\checkpoints\\data\\pub \
        --output benchmarks/results/checkpoints-local.json
"""
import argparse
import datetime
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import statistics
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import mlcodec  # noqa: E402
from mlcodec import st  # noqa: E402
from mlcodec import torch_ckpt as tc  # noqa: E402

SCHEMA = "mlcodec-checkpoint-benchmark/1"
MB = 1_000_000


def has_module(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except Exception:
        return None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stats(seconds):
    return {"median": statistics.median(seconds), "best": min(seconds)}


def rate(raw_bytes, seconds):
    return {"median": raw_bytes / MB / seconds["median"],
            "best": raw_bytes / MB / seconds["best"]}


def row(codec, status, raw, compressed=None, enc=None, dec=None, exact=None,
        notes=None):
    return {
        "codec": codec,
        "status": status,
        "raw_bytes": raw,
        "compressed_bytes": compressed,
        "size_ratio": (compressed / raw) if (compressed is not None and raw) else None,
        "encode_mb_per_s": rate(raw, enc) if enc else None,
        "decode_mb_per_s": rate(raw, dec) if dec else None,
        "seconds": {"encode": enc, "decode": dec} if enc else None,
        "exact": exact,
        "version": package_version(codec),
        "notes": notes or [],
    }


def time_mlcodec_file(target, base, tmp, threads, level, reps):
    out = os.path.join(tmp, "coded.fdlt")
    restored = os.path.join(tmp, "restored.safetensors")
    enc_t, dec_t, sizes, exact = [], [], [], []
    st.compress_file(target, out, base=base, threads=threads, level=level)  # untimed warmup
    st.decompress_file(out, restored, base=base, threads=threads)
    for _ in range(reps):
        t = time.perf_counter()
        size, raw = st.compress_file(target, out, base=base, threads=threads, level=level)
        enc_t.append(time.perf_counter() - t)
        t = time.perf_counter()
        st.decompress_file(out, restored, base=base, threads=threads)
        dec_t.append(time.perf_counter() - t)
        sizes.append(size)
        exact.append(sha256(target) == sha256(restored))
    return row("mlcodec", "ok" if all(exact) else "error", raw, int(statistics.median(sizes)),
               stats(enc_t), stats(dec_t), all(exact),
               ["level=%d threads=%d" % (level, threads),
                "base=%s" % ("yes" if base else "no")])


def load_torch_state(path):
    """Load a local .pt checkpoint without executing pickled code."""
    if not has_module("torch"):
        raise RuntimeError("torch is not installed; --pt-pair needs torch")
    import torch
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError as e:
        raise RuntimeError("torch.load(weights_only=True) is required for --pt-pair: %s" % e) from e


def tensor_bytes(state):
    """Byte size of tensor leaves, excluding pickle container overhead."""
    tensors, _, _ = tc._flatten(state)
    return sum(int(v.numel()) * int(v.element_size()) for v in tensors.values())


def torch_state_exact(a, b):
    """Compare tensor bytes and scalar metadata; container classes may differ."""
    ta, oa, _ = tc._flatten(a)
    tb, ob, _ = tc._flatten(b)
    if set(ta) != set(tb) or set(oa) != set(ob):
        return False
    for k in ta:
        if mlcodec._as_numpy(ta[k])[0].tobytes() != mlcodec._as_numpy(tb[k])[0].tobytes():
            return False
    return all(repr(oa[k]) == repr(ob[k]) for k in oa)


def time_mlcodec_torch_pair(target, base, raw, tmp, threads, level, reps):
    out = os.path.join(tmp, "coded.fdls")

    def save():
        if base is None:
            return mlcodec.torch_save(out, target, threads=threads, level=level)
        return mlcodec.torch_save(out, target, prev=base, threads=threads, level=level)

    def load():
        if base is None:
            return mlcodec.torch_load(out, threads=threads)
        return mlcodec.torch_load(out, prev=base, threads=threads)

    save(); load()                               # untimed warmup
    enc_t, dec_t, sizes, exact = [], [], [], []
    for _ in range(reps):
        t = time.perf_counter()
        size, got_raw = save()
        enc_t.append(time.perf_counter() - t)
        t = time.perf_counter()
        restored = load()
        dec_t.append(time.perf_counter() - t)
        sizes.append(size)
        exact.append(torch_state_exact(target, restored))
    return row("mlcodec", "ok" if all(exact) else "error", raw, int(statistics.median(sizes)),
               stats(enc_t), stats(dec_t), all(exact),
               ["level=%d threads=%d" % (level, threads),
                "base=%s" % ("yes" if base is not None else "no"),
                "rate is over tensor bytes, not .pt file bytes", "1 untimed warmup"])


def time_byte_codecs(raw_bytes, reps, exact_bytes, zipnn_ok=True):
    out = []
    pristine = bytes(bytearray(exact_bytes))

    def fresh():
        # ZipNN 0.5.4 mutates its input; bytes(b) would return b itself, so copy
        # through bytearray and give every codec and repetition its own buffer.
        return bytes(bytearray(raw_bytes))

    zstd = None
    if has_module("zstandard"):
        import zstandard
        zstd = zstandard.ZstdCompressor(level=3)
    if zstd is not None:
        warm = zstd.compress(fresh())
        zstandard.ZstdDecompressor().decompress(warm)   # untimed warmup
        enc_t, dec_t, sizes, exact = [], [], [], []
        for _ in range(reps):
            data = fresh()
            t = time.perf_counter(); blob = zstd.compress(data); enc_t.append(time.perf_counter() - t)
            t = time.perf_counter(); back = zstandard.ZstdDecompressor().decompress(blob); dec_t.append(time.perf_counter() - t)
            sizes.append(len(blob)); exact.append(back == pristine)
        out.append(row("zstandard", "ok" if all(exact) else "error", len(raw_bytes),
                       int(statistics.median(sizes)), stats(enc_t), stats(dec_t), all(exact),
                       ["level=3", "single-file baseline; delta reference not used",
                        "1 untimed warmup"]))
    else:
        out.append(row("zstandard", "skipped", len(raw_bytes), notes=["zstandard not installed"]))

    if zipnn_ok and has_module("zipnn"):
        try:
            import zipnn
            cls = getattr(zipnn, "ZipNN", None)
            if cls is None:
                raise AttributeError("zipnn has no ZipNN class; adapter needs updating")
            obj = cls(input_format="byte", bytearray_dtype="float32", method="AUTO", threads=0)
            warm = obj.compress(fresh())
            obj.decompress(warm)                 # untimed first call
            enc_t, dec_t, sizes, exact = [], [], [], []
            for _ in range(reps):
                data = fresh()
                t = time.perf_counter(); blob = obj.compress(data); enc_t.append(time.perf_counter() - t)
                t = time.perf_counter(); back = obj.decompress(blob); dec_t.append(time.perf_counter() - t)
                sizes.append(len(blob)); exact.append(bytes(back) == pristine)
            out.append(row("zipnn", "ok" if all(exact) else "error", len(raw_bytes),
                           int(statistics.median(sizes)), stats(enc_t), stats(dec_t), all(exact),
                           ["single-file byte mode, bytearray_dtype=float32, method=AUTO",
                            "input buffers isolated from ZipNN mutation; any internal copy is timed",
                            "1 untimed warmup"]))
        except Exception as e:
            out.append(row("zipnn", "unavailable", len(raw_bytes),
                           notes=["zipnn API probe failed: %s: %s" % (type(e).__name__, e)]))
    else:
        out.append(row("zipnn", "skipped", len(raw_bytes), notes=["zipnn not installed"]))
    return out


def discover_pairs(folder):
    """Pair safetensors files with the same prefix and consecutive step numbers."""
    import re
    files = []
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".safetensors"):
            continue
        m = re.search(r"^(.*?)(\d+)\.safetensors$", name)
        if m:
            files.append((m.group(1), int(m.group(2)), os.path.join(folder, name)))
    pairs = []
    by_prefix = {}
    for prefix, step, path in files:
        by_prefix.setdefault(prefix, []).append((step, path))
    for prefix, items in by_prefix.items():
        items.sort()
        for (s0, p0), (s1, p1) in zip(items, items[1:]):
            pairs.append({"name": "%s%d_vs_%s%d" % (prefix, s1, prefix, s0),
                          "target": p1, "base": p0,
                          "notes": ["auto-discovered; step spacing %d" % (s1 - s0)]})
    return pairs


def load_numpy_state(path, max_bytes):
    """Load a suffix of tensors from a safetensors file, capped by raw bytes."""
    if has_module("safetensors"):
        from safetensors.numpy import load_file
        arrays = load_file(path)
    else:
        arrays = {}
        mm, hb, h, _ = st._open_st(path)
        for name, v in st._tensors(h):
            a, e = v["data_offsets"]
            arrays[name] = np.array(np.frombuffer(mm, np.uint8, e - a, a).view(
                st._NP.get(v["dtype"], "uint8")))
    keys = sorted(arrays)
    chosen, total = {}, 0
    for k in keys:
        a = np.ascontiguousarray(arrays[k])
        if total + a.nbytes > max_bytes:
            continue
        chosen[k] = a
        total += a.nbytes
    if not chosen:
        raise ValueError("no tensor in %s fits max_bytes=%d" % (path, max_bytes))
    return chosen, total


def warm_optimizer_paths(single_p, delta_p, target, base, args):
    """One untimed save/load cycle so first-call setup is outside all timers."""
    mlcodec.torch_save(single_p, target, threads=args.threads, level=args.level)
    mlcodec.torch_save(delta_p, target, prev=base, threads=args.threads, level=args.level)
    mlcodec.torch_load(delta_p, prev=base, threads=args.threads)
    mlcodec.torch_load(single_p, threads=args.threads)


def time_optimizer_case(path, args):
    """Generate Adam-like weights + moments from a real model and time delta save/load."""
    arrays, raw = load_numpy_state(path, args.max_mb * MB)
    rng = np.random.default_rng(args.seed)
    base, target = {}, {}
    for name, a in arrays.items():
        if a.dtype not in (np.dtype("float32"), np.dtype("float16")):
            continue
        # Keep only a few tensors so moments do not triple memory use.
        if len(base) >= args.max_tensors:
            break
        w = np.ascontiguousarray(a)
        perturb = (rng.standard_normal(w.size) * 0.0002).astype(w.dtype).reshape(w.shape)
        target_w = np.ascontiguousarray(w + perturb)
        base["model." + name] = w
        target["model." + name] = target_w
        base["optimizer.exp_avg." + name] = np.ascontiguousarray(rng.standard_normal(w.shape).astype(np.float32) * 0.001)
        target["optimizer.exp_avg." + name] = np.ascontiguousarray(base["optimizer.exp_avg." + name] + 0.0001)
        base["optimizer.exp_avg_sq." + name] = np.ascontiguousarray(rng.random(w.shape, dtype=np.float32) * 1e-6)
        target["optimizer.exp_avg_sq." + name] = np.ascontiguousarray(base["optimizer.exp_avg_sq." + name] + 1e-9)
    raw = sum(v.nbytes for v in target.values())

    with tempfile.TemporaryDirectory() as d:
        single_p = os.path.join(d, "single.fdls")
        delta_p = os.path.join(d, "delta.fdls")
        warm_optimizer_paths(single_p, delta_p, target, base, args)
        single_t, delta_t, single_dec, delta_dec, sizes = [], [], [], [], []
        for _ in range(args.reps):
            t = time.perf_counter(); mlcodec.torch_save(single_p, target, threads=args.threads, level=args.level); single_t.append(time.perf_counter() - t)
            t = time.perf_counter(); mlcodec.torch_save(delta_p, target, prev=base, threads=args.threads, level=args.level); delta_t.append(time.perf_counter() - t)
            t = time.perf_counter(); a = mlcodec.torch_load(delta_p, prev=base, threads=args.threads); delta_dec.append(time.perf_counter() - t)
            t = time.perf_counter(); b = mlcodec.torch_load(single_p, threads=args.threads); single_dec.append(time.perf_counter() - t)
            sizes.append((os.path.getsize(single_p), os.path.getsize(delta_p)))
            exact = all(a[k].tobytes() == target[k].tobytes() for k in target) and \
                    all(b[k].tobytes() == target[k].tobytes() for k in target)
        if not exact:
            return {"status": "error", "notes": ["optimizer round trip was not exact"]}
        return {
            "status": "ok",
            "source": path,
            "tensors": len(target),
            "raw_bytes": raw,
            "single": row("mlcodec_single", "ok", raw, int(statistics.median([s[0] for s in sizes])),
                          stats(single_t), stats(single_dec), True,
                          ["level=%d threads=%d" % (level, args.threads) for level in [args.level]]),
            "delta": row("mlcodec_delta", "ok", raw, int(statistics.median([s[1] for s in sizes])),
                         stats(delta_t), stats(delta_dec), True,
                         ["prev kept in memory; simulated spacing=%d steps" % args.steps]),
            "notes": ["Optimizer state is generated, not from the real training run."],
        }


def time_torch_optimizer_case(state, args):
    """Generate Adam-like moments from a loaded torch state and time delta save/load."""
    tensors, _, _ = tc._flatten(state)
    rng = np.random.default_rng(args.seed)
    base, target = {}, {}
    used = 0
    for i, k in enumerate(sorted(tensors)):
        if len(base) >= 3 * args.max_tensors:
            break
        a, _ = mlcodec._as_numpy(tensors[k])
        if a.dtype not in (np.dtype("float32"), np.dtype("float16")):
            continue
        w = np.ascontiguousarray(a)
        if used + 3 * w.nbytes > args.max_mb * MB:
            continue
        used += 3 * w.nbytes
        perturb = (rng.standard_normal(w.size) * 0.0002).astype(w.dtype).reshape(w.shape)
        base["model.%d" % i] = w
        target["model.%d" % i] = np.ascontiguousarray(w + perturb)
        base["optimizer.exp_avg.%d" % i] = (
            rng.standard_normal(w.shape).astype(np.float32) * 0.001)
        target["optimizer.exp_avg.%d" % i] = base["optimizer.exp_avg.%d" % i] + 0.0001
        base["optimizer.exp_avg_sq.%d" % i] = rng.random(w.shape, dtype=np.float32) * 1e-6
        target["optimizer.exp_avg_sq.%d" % i] = (
            base["optimizer.exp_avg_sq.%d" % i] + 1e-9)
    if not target:
        raise ValueError("no float tensor in checkpoint fits max_mb=%s" % args.max_mb)
    raw = sum(v.nbytes for v in target.values())

    with tempfile.TemporaryDirectory() as d:
        single_p, delta_p = os.path.join(d, "single.fdls"), os.path.join(d, "delta.fdls")
        warm_optimizer_paths(single_p, delta_p, target, base, args)
        single_t, delta_t, single_dec, delta_dec, sizes = [], [], [], [], []
        for _ in range(args.reps):
            t = time.perf_counter()
            mlcodec.torch_save(single_p, target, threads=args.threads, level=args.level)
            single_t.append(time.perf_counter() - t)
            t = time.perf_counter()
            mlcodec.torch_save(delta_p, target, prev=base, threads=args.threads, level=args.level)
            delta_t.append(time.perf_counter() - t)
            t = time.perf_counter()
            a = mlcodec.torch_load(delta_p, prev=base, threads=args.threads)
            delta_dec.append(time.perf_counter() - t)
            t = time.perf_counter()
            b = mlcodec.torch_load(single_p, threads=args.threads)
            single_dec.append(time.perf_counter() - t)
            sizes.append((os.path.getsize(single_p), os.path.getsize(delta_p)))
            exact = all(np.ascontiguousarray(a[k]).tobytes() == v.tobytes()
                        for k, v in target.items()) and \
                    all(np.ascontiguousarray(b[k]).tobytes() == v.tobytes()
                        for k, v in target.items())
        if not exact:
            return {"status": "error", "notes": ["optimizer round trip was not exact"]}
        return {
            "status": "ok",
            "source": "generated from torch state",
            "tensors": len(target),
            "raw_bytes": raw,
            "single": row("mlcodec_single", "ok", raw,
                          int(statistics.median([s[0] for s in sizes])),
                          stats(single_t), stats(single_dec), True,
                          ["level=%d threads=%d" % (args.level, args.threads)]),
            "delta": row("mlcodec_delta", "ok", raw,
                         int(statistics.median([s[1] for s in sizes])),
                         stats(delta_t), stats(delta_dec), True,
                         ["prev kept in memory; simulated spacing=%d steps" % args.steps]),
            "notes": ["Optimizer state is generated, not from the real training run."],
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair", action="append", default=[], metavar="TARGET[=BASE]",
                   help="a target safetensors file, optionally TARGET=BASE for delta coding")
    p.add_argument("--pt-pair", action="append", default=[], metavar="TARGET[=BASE]",
                   help="a local .pt checkpoint loaded with weights_only=True; BASE enables delta")
    p.add_argument("--discover", help="auto-pair *.safetensors files by step number in this directory")
    p.add_argument("--output", default="benchmarks/results/checkpoints-local.json")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--level", type=int, default=0)
    p.add_argument("--max-mb", type=float, default=64.0)
    p.add_argument("--max-tensors", type=int, default=12)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20261124)
    p.add_argument("--no-optimizer", action="store_true")
    args = p.parse_args()

    pairs = []
    for spec in args.pair:
        if "=" in spec:
            target, base = spec.split("=", 1)
        else:
            target, base = spec, None
        pairs.append({"name": os.path.basename(target), "target": target, "base": base,
                      "kind": "st", "notes": []})
    for spec in args.pt_pair:
        if "=" in spec:
            target, base = spec.split("=", 1)
        else:
            target, base = spec, None
        pairs.append({"name": os.path.basename(target), "target": target, "base": base,
                      "kind": "pt",
                      "notes": ["torch checkpoint, weights_only=True; spacing=%d epochs"
                                % args.steps]})
    if args.discover:
        pairs.extend(discover_pairs(args.discover))
    if not pairs:
        p.error("give --pair TARGET[=BASE], --pt-pair TARGET[=BASE] or --discover DIR")

    report = {
        "schema": SCHEMA,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "environment": {
            "python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(),
            "mlcodec": getattr(mlcodec, "__version__", None),
            "numpy": np.__version__,
        },
        "configuration": dict(vars(args), warmup=1),
        "cases": [],
    }

    for pair in pairs:
        target = pair["target"]
        base = pair["base"]
        print("benchmarking", pair["name"], flush=True)
        kind = pair.get("kind", "st")
        with tempfile.TemporaryDirectory() as d:
            if kind == "pt":
                target_state = load_torch_state(target)
                base_state = load_torch_state(base) if base else None
                raw = tensor_bytes(target_state)
                results = [time_mlcodec_torch_pair(target_state, base_state, raw, d,
                                                   args.threads, args.level, args.reps)]
                notes = list(pair.get("notes", []))
                notes.append("byte codecs use .pt file bytes; mlcodec uses %d tensor bytes" % raw)
            else:
                results = [time_mlcodec_file(target, base, d, args.threads, args.level, args.reps)]
                notes = list(pair.get("notes", []))
            raw_bytes = open(target, "rb").read()
            results.extend(time_byte_codecs(raw_bytes, args.reps, raw_bytes))
        case = {"name": pair["name"], "target": target, "base": base,
                "notes": notes, "codecs": results}
        if not args.no_optimizer:
            try:
                if kind == "pt":
                    case["optimizer_state"] = time_torch_optimizer_case(target_state, args)
                else:
                    case["optimizer_state"] = time_optimizer_case(target, args)
            except Exception as e:
                case["optimizer_state"] = {"status": "error",
                                           "notes": ["%s: %s" % (type(e).__name__, e)]}
        report["cases"].append(case)

    out = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(out), suffix=".json")
    os.close(fd)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    os.replace(tmp, out)
    print("wrote", out)
    for case in report["cases"]:
        for r in case["codecs"]:
            if r["status"] == "ok" and r["size_ratio"] is not None:
                print("  %-12s %-10s %.1f%%  %.0f/%.0f MB/s" % (
                    case["name"], r["codec"], 100 * r["size_ratio"],
                    r["encode_mb_per_s"]["median"], r["decode_mb_per_s"]["median"]))


if __name__ == "__main__":
    main()
