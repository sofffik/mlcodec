"""Fused CPU application must preserve all bit patterns, including NaNs and signed zero."""
import numpy as np
import pytest

native = pytest.importorskip("_mlcodec_versions_native")


@pytest.mark.parametrize("width", [1, 2, 4, 8])
def test_apply_and_undo(width):
    from mlcodec_versions import _ordn, _pack_level

    rng = np.random.default_rng(445)
    base = np.arange(65536, dtype=np.uint16)
    rng.shuffle(base)
    # Cover all int16 deltas and a stream with sparse escapes at block boundaries.
    sparse = rng.integers(-127, 128, size=base.size, dtype=np.int16)
    sparse[::53] = -32768
    sparse[[1023, 1024, 2047, 2048, -1]] = 32767
    for delta in (np.arange(-32768, 32768, dtype=np.int16), sparse, sparse[:1025], sparse[:0]):
        initial = base[:delta.size]
        weights = initial.copy()
        codes, _, tail = _pack_level(delta, width)
        codes.flags.writeable = tail.flags.writeable = False
        expected = _ordn((_ordn(initial).astype(np.int32) + delta).astype(np.uint16))
        assert native.apply_delta(weights, codes, width, tail, 1) is None
        np.testing.assert_array_equal(weights, expected)
        native.apply_delta(weights, codes, width, tail, -1)
        np.testing.assert_array_equal(weights, initial)


@pytest.mark.parametrize("width", [1, 2, 4, 8])
def test_bad_tail_leaves_weights_unchanged(width):
    from mlcodec_versions import _pack_level

    delta = np.ones(2049, np.int16)
    delta[::2] = 0
    delta[-1] = -32768
    codes, _, tail = _pack_level(delta, width)
    before = np.arange(len(delta), dtype=np.uint16)
    weights = before.copy()
    for bad in (tail[:-1], np.append(tail, np.int16(1))):
        with pytest.raises(ValueError):
            native.apply_delta(weights, codes, width, bad, -1)
        np.testing.assert_array_equal(weights, before)


def test_validation_precedes_first_write():
    weights = np.arange(4, dtype=np.uint16)
    before = weights.copy()
    codes = np.array([1, 2, 3, 128], np.uint8)
    tail = np.array([-128], np.int16)
    for args in [(weights, codes, 8, tail, 0), (weights, codes, 8, tail, 2),
                 (weights, codes, 3, tail, 1), (weights, codes[:-1], 8, tail, 1),
                 (weights, np.append(codes, np.uint8(1)), 8, tail, 1),
                 (weights, weights.view(np.uint8)[-4:], 8, tail[:0], 1),
                 (weights, codes, 8, weights.view(np.int16)[-1:], 1),
                 (weights, codes.view(np.int8), 8, tail, 1),
                 (weights, codes, 8, tail.view(np.uint16), 1),
                 (weights.view(np.int16), codes, 8, tail, 1),
                 (weights[::-1], codes, 8, tail, 1)]:
        with pytest.raises((BufferError, ValueError)):
            native.apply_delta(*args)
        np.testing.assert_array_equal(weights, before)
    weights.flags.writeable = False
    with pytest.raises((BufferError, ValueError)):
        native.apply_delta(weights, codes, 8, tail, 1)
    np.testing.assert_array_equal(weights, before)
