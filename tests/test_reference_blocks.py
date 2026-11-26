"""pytest tests/  (or: python tests/test_reference_blocks.py)      NumPy only.

Blocks coded against a reference when little has changed: a tensor identical to its reference, a few values changed,
whole rows changed. The unchanged values are marked and only the changed ones are coded (block mode 11)."""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mlcodec


def _rt(a, ref, level=0, threads=1):
    c = mlcodec.compress(a, ref, threads=threads, level=level)
    b = mlcodec.decompress(c, a.dtype, a.shape, ref=ref, threads=threads)
    assert np.asarray(b).tobytes() == a.tobytes()
    return len(c) / a.nbytes


def _cases(dtype, n, r):
    base = (r.standard_normal(n) * 0.02).astype(dtype); u = base.view(np.uint16 if dtype == np.float16 else np.uint32)
    def bump(mask, hi): x = u.copy(); x[mask] += r.integers(1, hi, int(mask.sum())).astype(u.dtype); return x.view(dtype)
    rows = np.repeat(r.random(n // 512 + 1) < 0.3, 512)[:n]
    return base, {"same": base.copy(), "2% changed": bump(r.random(n) < 0.02, 3), "30% changed": bump(r.random(n) < 0.3, 4), "60% changed": bump(r.random(n) < 0.6, 4),
                  "90% changed": bump(r.random(n) < 0.9, 4), "30% of the rows": bump(rows, 200), "one value": bump(np.arange(n) == n // 3, 2), "last value": bump(np.arange(n) == n - 1, 2)}


def test_unchanged_values_are_marked():
    r = np.random.default_rng(12)
    for dtype in (np.float16, np.float32):
        base, cases = _cases(dtype, 1_300_011, r)                                           # two blocks, the second one short
        for level in (0, 1):
            sizes = {k: _rt(v, base, level) for k, v in cases.items()}
            assert sizes["same"] < 1e-4 and sizes["one value"] < 2e-3 and sizes["last value"] < 2e-3, sizes
            assert sizes["2% changed"] < 0.03 and sizes["30% changed"] < 0.16 and sizes["30% of the rows"] < 0.30, sizes
            assert sizes["2% changed"] < sizes["30% changed"] < sizes["60% changed"] < sizes["90% changed"], sizes
        for k, v in cases.items():
            assert _rt(v, base, 0, threads=3) == _rt(v, base, 0, threads=1), k              # same bytes for any thread count
    for n in (1, 7, 8, 9, 255, 256, 257, 1000, 16383, 16385):                               # sizes around the switch-on points
        for dtype in (np.float16, np.float32):
            base, cases = _cases(dtype, max(n, 2), r)
            for k, v in cases.items(): _rt(v[:n], base[:n], 0); _rt(v[:n], base[:n], 1)


def test_fast_profile_is_fast_on_small_changes():
    """Not a benchmark: only that a tensor equal to its reference no longer takes longer than an ordinary difference."""
    r = np.random.default_rng(13); n = 6_000_000
    base = (r.standard_normal(n) * 0.02).astype(np.float16); other = (base.astype(np.float32) * np.float32(1.01)).astype(np.float16)
    def best(f):
        b = 1e9
        for _ in range(3):
            t = time.perf_counter(); f(); b = min(b, time.perf_counter() - t)
        return b
    c_same, c_diff = mlcodec.compress(base, base, threads=1), mlcodec.compress(other, base, threads=1)
    t_same = best(lambda: mlcodec.decompress(c_same, base.dtype, base.shape, ref=base, threads=1))
    t_diff = best(lambda: mlcodec.decompress(c_diff, base.dtype, base.shape, ref=base, threads=1))
    assert t_same < t_diff, (t_same, t_diff)
    print("decode of a tensor equal to its reference: %.0f MB/s; of an ordinary difference: %.0f MB/s" % (base.nbytes / 1e6 / t_same, base.nbytes / 1e6 / t_diff))


if __name__ == "__main__":
    test_unchanged_values_are_marked(); test_fast_profile_is_fast_on_small_changes(); print("reference-block tests passed")
