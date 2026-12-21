"""Measure verified CPU pair application and reversal at different SIMD and thread settings."""
import argparse
import statistics
import time

import numpy as np

from mlcodec_versions import _native, _ordn, _pack_level


def measure(bits, delta, width, workers, cycles):
    codes, _, tail = _pack_level(delta, width)
    expected = _ordn(_ordn(bits) + delta.view(np.uint16))
    weights = bits.copy()
    modes = ["scalar", "avx2", "avx512"]
    modes = modes[:modes.index(_native.simd_backend()) + 1] if hasattr(_native, "simd_backend") else ["legacy"]
    for mode in modes:
        for threads in workers if mode != "legacy" else [1]:
            args = (threads, mode) if mode != "legacy" else ()
            times = []
            for step in range(cycles + 1):
                for direction in (1, -1):
                    tick = time.perf_counter_ns()
                    _native.apply_delta(weights, codes, width, tail, direction, *args)
                    elapsed = (time.perf_counter_ns() - tick) / 1e6
                    if step:
                        times.append(elapsed)
                    else:
                        np.testing.assert_array_equal(weights, bits if direction < 0 else expected)
            np.testing.assert_array_equal(weights, bits)
            print(f"{width}-bit {mode}, worker limit {threads}, {statistics.median(times):.3f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elements", type=int, default=1 << 23)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--cycles", type=int, default=10)
    args = parser.parse_args()
    if not hasattr(_native, "apply_delta"):
        parser.error("build the optional C++ extension first")
    if min(args.elements, args.cycles) <= 0 or any(not 1 <= n <= 256 for n in args.threads):
        parser.error("elements and cycles must be positive, thread counts must be in 1..256")
    rng = np.random.default_rng(45)
    bits = rng.integers(0, 65536, args.elements, dtype=np.uint16)
    print(f"{args.elements:,} weights, medians of {args.cycles * 2} calls after warmup")
    for width in (1, 8, 2, 4):  # Retain the seeded 1- and 8-bit control inputs.
        delta = np.zeros(args.elements, dtype=np.int16)
        if width > 1:
            limit = (1 << (width - 1)) - 1
            delta[:] = rng.integers(-limit, limit + 1, args.elements, dtype=np.int16)
        delta[::53] = -32768
        measure(bits, delta, width, args.threads, args.cycles)


if __name__ == "__main__":
    main()
