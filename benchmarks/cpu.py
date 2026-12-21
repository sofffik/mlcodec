"""Measure CPU switching and prompt processing within each first-token request.

The default tiny attention model runs offline. Supply three local checkpoint
directories for a real pair. Run with --compact to time a CompactPair alone.
"""
import argparse
import gc
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import torch

if __package__:
    from . import compare
else:
    import compare


def _prepare(args, base, targets):
    switch, details, source = compare._route(
        "pair", base, targets, "cpu", "exclusive", args.switch_threads, args.streaming
    )
    # The switch closure holds the original store. Let both go before timing
    # the independent compact model, including when the source is on A.
    del switch
    packed = source.cache_info()["packed_bytes"]
    storage = {"source_delta_bytes": details["delta_bytes"], "pair_bytes": details["pair_bytes"],
               "source_packed_bytes": packed}
    if args.compact:
        from mlcodec_compact import CompactPair

        live = CompactPair.from_store(source, "a", "b")
        storage["compact"] = live.summary()
        packed = live.memory_bytes()
    else:
        live = source
    weights = sum(p.numel() * p.element_size() for p in live.model.parameters())
    storage.update(weight_bytes=weights, packed_bytes=packed, working_plus_packed_bytes=weights + packed)
    return live, storage


def _measure(live, targets, ids, args, order):
    references = {}
    samples = {}
    for count in args.threads:
        torch.set_num_threads(count)
        expected = {name: compare._logits(model, ids) for name, model in targets.items()}
        references[count] = expected
        for name in ("a", "b", "a"):
            live.use(name)
            compare._check(live.model, targets[name], ids, expected[name])
        samples[count] = {"switch": [], "prefill": [], "ttft": []}

    for count in order:
        torch.set_num_threads(count)
        expected = references[count]
        row = samples[count]
        for cycle in range(args.warmup + args.repeats):
            for name in ("b", "a"):
                start = time.perf_counter_ns()
                live.use(name)
                middle = time.perf_counter_ns()
                logits = compare._logits(live.model, ids)
                token = logits.argmax(-1).item()
                end = time.perf_counter_ns()
                if not torch.equal(logits, expected[name]) or token != expected[name].argmax(-1).item():
                    raise AssertionError(f"first-token mismatch for {name} at {count} threads")
                if cycle >= args.warmup:
                    row["switch"].append((middle - start) / 1e6)
                    row["prefill"].append((end - middle) / 1e6)
                    row["ttft"].append((end - start) / 1e6)

    first = references[args.threads[0]]
    results = {}
    for count, row in samples.items():
        expected = references[count]
        results[str(count)] = {
            "verified": True,
            "same_logits_as_first_setting": all(torch.equal(first[k], x) for k, x in expected.items()),
            "tokens": {key: logits.argmax(-1).item() for key, logits in expected.items()},
            **{metric: compare._stats(values) for metric, values in row.items()},
        }
    return results


@torch.inference_mode()
def benchmark(args):
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(args.seed)
            base, targets, ids = compare._models(args)
        live, storage = _prepare(args, base, targets)
        del base
        gc.collect()
        order = args.threads + args.threads[::-1]
        results = _measure(live, targets, ids, args, order)
    finally:
        torch.set_num_threads(previous)

    native = compare.versions._native
    return {
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__,
            "transformers": version("transformers") if args.base else None,
            "machine": platform.machine(), "device": "cpu",
            "simd": native.simd_backend() if hasattr(native, "simd_backend") else None,
            "switch_threads": args.switch_threads,
        },
        "workload": {
            "base": args.base or "tiny-random-causal", "a": args.a, "b": args.b,
            "dtype": args.dtype, "seed": args.seed, "prompt_length": args.prompt_length,
            "compact": args.compact, "streaming_pack": args.streaming,
            "thread_order": order, "warmup_cycles_per_block": args.warmup,
            "measured_cycles_per_block": args.repeats,
        },
        "measurement": (
            "Each block alternates A to B and B to A. TTFT starts before switching and ends "
            "at the first greedy token. Prefill includes token selection. Input IDs are ready. "
            "Working plus packed bytes excludes reference models, buffers, extra copies and scratch."
        ),
        "storage": storage,
        "results": results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", help="local base checkpoint")
    parser.add_argument("--a", help="first local fine-tune")
    parser.add_argument("--b", help="second local fine-tune")
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--compact", action="store_true", help="time only the compact layout")
    parser.add_argument("--streaming", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4], help="PyTorch thread counts")
    parser.add_argument("--switch-threads", type=int, default=4, help="native worker limit")
    parser.add_argument("--prompt-length", type=int, default=32)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--warmup", type=int, default=1, help="warmup round trips per block")
    parser.add_argument("--repeats", type=int, default=3, help="timed round trips per block")
    parser.add_argument("--output", type=Path, help="also write the JSON report here")
    parser.set_defaults(local_files_only=True, tiny_hf=False)
    args = parser.parse_args(argv)
    if any((args.base, args.a, args.b)) and not all((args.base, args.a, args.b)):
        parser.error("use --base, --a and --b together")
    if min(args.threads) < 1 or len(set(args.threads)) != len(args.threads):
        parser.error("--threads requires distinct positive thread counts")
    if not 1 <= args.switch_threads <= 256:
        parser.error("--switch-threads must be between 1 and 256")
    if args.repeats < 1 or args.prompt_length < 1 or args.warmup < 0:
        parser.error("repeats and prompt length must be positive and warmup must be nonnegative")
    report = json.dumps(benchmark(args), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
