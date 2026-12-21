"""Cross-check the optional C++ scan against the NumPy implementation."""
import numpy as np
import pytest

native = pytest.importorskip("_mlcodec_versions_native")


@pytest.mark.parametrize("start", [0, 250, 2**31 + 19, 2**40 + 1])
def test_scan_all_bits(start):
    from mlcodec_versions import _checksum_np, _ordn

    # Include all possible wrapped deltas and the transitions around the sign bit.
    values = np.arange(65536, dtype=np.uint16)
    base = np.concatenate((np.zeros_like(values), values))
    ver = np.concatenate((values, np.roll(values, 3)))
    out = np.empty(base.size, dtype=np.int16)
    stats = native.analyze(base, ver, out, start)
    expected = (_ordn(ver).astype(np.int32) - _ordn(base).astype(np.int32)).astype(np.int16)
    np.testing.assert_array_equal(out, expected)
    counts = tuple(int((np.abs(expected.astype(np.int32)) > k).sum()) for k in (0, 1, 7, 127))
    assert stats == counts + _checksum_np(ver, start)


def test_scan_buffers():
    data = np.arange(10, dtype=np.uint16)
    out = np.empty(data.size, dtype=np.int16)
    assert native.analyze(data[:0], data[:0], out[:0], 0) == (0,) * 6
    for invalid in (data[::2], data[1:], data.view(np.float16), data.reshape(2, 5),
                    data.astype(np.dtype("u2").newbyteorder("S"))):
        with pytest.raises((BufferError, ValueError)):
            native.analyze(data, invalid, out, 0)
    with pytest.raises(ValueError):
        native.analyze(data, data, out, -1)
    with pytest.raises(ValueError):
        native.analyze(data, data, data.view(np.int16), 0)
    out.flags.writeable = False
    with pytest.raises((BufferError, ValueError)):
        native.analyze(data, data, out, 0)


@pytest.mark.parametrize("width", [1, 2, 4, 8])
def test_packing_matches_numpy(width):
    import mlcodec_versions as v

    values = np.arange(-32768, 32768, dtype=np.int16)
    np.random.default_rng(15).shuffle(values)
    for size in (0, 1, 7, 1023, 1024, 1025, len(values)):
        d = values[:size]
        expected = v._pack_level(d, width)
        actual = v._pack_level(d, width, expected[2].size)
        for got, want in zip(actual, expected):
            assert got.dtype == want.dtype
            np.testing.assert_array_equal(got, want)


def test_pack_rejects_inconsistent_buffers():
    d = np.array([0, 1, -2, -32768], dtype=np.int16)
    c = np.empty(1, dtype=np.uint8)
    o = np.empty(1, dtype=np.int32)
    rest = np.empty(2, dtype=np.int16)
    for invalid in [(d, 3, c, o, rest), (d, 2, c, o[:0], rest), (d, 2, c, o, rest[:1]),
                    (d, 2, c, o, d[:2]), (d, 2, d.view(np.uint8)[:1], o, rest)]:
        with pytest.raises(ValueError):
            native.pack_level(*invalid)
