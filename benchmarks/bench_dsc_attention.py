"""Time a new revision with full, prefix-only and local attention computation.

Use --files BEFORE AFTER for your own files, --scenarios for a quick check,
or --history REPO for real file revisions.
CSV rows contain seconds. The summary goes to stderr.
"""
import argparse
import csv
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from examples.dsc_attention import full_pass, history_pairs, model, reuse  # noqa: E402


def scenarios():
    """Vary the location of one insertion, then replace the whole input."""
    rng = np.random.default_rng(2026)
    original = rng.bytes(4096)
    for name, position in (("near-start", 128), ("middle", 2048), ("append", len(original))):
        edited = original[:position] + b"!" + original[position:]
        yield name, "synthetic", original, edited
    yield "unrelated", "synthetic", original, rng.bytes(len(original))


def measure(pairs, output, repeats=4):
    embeddings, projections = model()
    window = 64
    methods = ("full", "prefix", "dictionary", "local")
    totals = dict.fromkeys(("old", *methods), 0.0)
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["path", "revision", "old_bytes", "new_bytes", "cache_bytes", "old_s"] +
                    [f"{name}_{i + 1}_s" for name in methods for i in range(repeats)])
    wins = count = 0
    for count, (path, commit, old, new) in enumerate(pairs, 1):
        start = perf_counter_ns()
        cached = full_pass(old, embeddings, projections, window)
        old_s = (perf_counter_ns() - start) / 1e9

        def run(name):
            if name == "full":
                return full_pass(new, embeddings, projections, window)
            layers = reuse(old, new, embeddings, projections, window, cached=cached, method=name)
            return [states for states, _ in layers]

        if count == 1:
            for name in methods:
                run(name)
        times = {name: [] for name in methods}
        for i in range(repeats):
            outputs = {}
            order = methods if count % 2 else methods[::-1]
            shift = (i + count - 1) % len(methods)
            for name in order[shift:] + order[:shift]:
                start = perf_counter_ns()
                result = run(name)
                elapsed = perf_counter_ns() - start
                times[name].append(elapsed / 1e9)
                outputs[name] = result
            for name in methods[1:]:
                for layer in range(len(projections)):
                    np.testing.assert_allclose(outputs[name][layer], outputs["full"][layer],
                                               atol=1e-12, rtol=0, equal_nan=False)
            del outputs, result
        medians = {name: statistics.median(times[name]) for name in methods}
        wins += medians["local"] < medians["prefix"]
        totals["old"] += old_s
        for name in methods:
            totals[name] += medians[name]
        writer.writerow([path, commit, len(old), len(new), sum(x.nbytes for x in cached), old_s] +
                        [value for name in methods for value in times[name]])
        output.flush()
        del cached
    if not count:
        raise ValueError("no revision pairs")
    if count == 1:
        print(f"All layers matched the full pass. Median edit time over {repeats} runs:", file=sys.stderr)
        for name in methods:
            print(f"{name}: {1000 * totals[name]:.3f} ms", file=sys.stderr)
        return
    print(f"{count} pairs, {repeats} repeats. Times in seconds sum the median for each edit.",
          file=sys.stderr)
    print("The original was measured once per pair.", file=sys.stderr)
    for name in methods:
        print(f"{name}: edit {totals[name]:.3f}, including original {totals['old'] + totals[name]:.3f}",
              file=sys.stderr)
    print(f"Local reuse beat prefix reuse in {wins} of {count} pairs.", file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--files", nargs=2, type=Path, metavar=("BEFORE", "AFTER"),
                        help="two nonempty local files, older version first")
    inputs.add_argument("--history", metavar="REPO", help="full mlcodec clone with dev history")
    inputs.add_argument("--scenarios", action="store_true", help="four small synthetic edits")
    args = parser.parse_args(argv)
    if args.files:
        try:
            old, new = (path.read_bytes() for path in args.files)
        except OSError as exc:
            parser.error(str(exc))
        if not old or not new:
            parser.error("both files must be nonempty")
        measure([("local", "edited", old, new)], sys.stdout)
    elif args.scenarios:
        measure(scenarios(), sys.stdout, repeats=8)
    else:
        measure(history_pairs(args.history), sys.stdout)


if __name__ == "__main__":
    main()
