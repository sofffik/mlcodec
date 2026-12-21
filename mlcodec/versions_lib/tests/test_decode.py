"""Verify sequential native decoding against NumPy packing and block offsets."""
import numpy as np
import pytest

native = pytest.importorskip("_mlcodec_versions_native")


@pytest.mark.parametrize("width", [1, 2, 4, 8])
def test_decode_level_and_block_slices(width):
    from mlcodec_versions import BLK, _pack_level

    values = np.arange(-32768, 32768, dtype=np.int16)
    np.random.default_rng(12).shuffle(values)
    # Exercise common small deltas as well as every possible int16 escape.
    small = np.arange(-128, 129, dtype=np.int16).repeat(8)
    values = np.concatenate((small, values, small[:1]))
    per = 8 // width
    for n in (0, 1, 7, 1023, 1024, 1025, values.size):
        codes, offsets, tail = _pack_level(values[:n], width)
        out = np.empty(n, np.int16)
        assert native.decode(codes, width, tail, out) is None
        np.testing.assert_array_equal(out, values[:n])
        for block, start in enumerate(range(0, n, BLK)):
            end = min(start + BLK, n)
            stop = offsets[block + 1] if end < n else tail.size
            chunk = np.empty(end - start, np.int16)
            native.decode(codes[start // per:(end + per - 1) // per], width,
                          tail[offsets[block]:stop], chunk)
            np.testing.assert_array_equal(chunk, values[start:end])


def test_decode_tail_padding_and_unaligned_buffers():
    # The three high slots in the final byte are padding, even if set to escapes.
    codes = np.array([0b11100100, 0b11111101], np.uint8)
    tail = np.ndarray(1, dtype=np.int16, buffer=bytearray(3), offset=1)
    tail[0] = -32768
    out = np.ndarray(5, dtype=np.int16, buffer=bytearray(11), offset=1)
    codes.flags.writeable = tail.flags.writeable = False
    native.decode(codes, 2, tail, out)
    np.testing.assert_array_equal(out, [0, 1, -1, -32768, 1])


def test_decode_rejects_invalid_buffers():
    codes = np.array([0b11100100], np.uint8)
    tail = np.array([-32768], np.int16)
    out = np.empty(4, np.int16)
    for args in [(codes, 0, tail, out), (codes, 3, tail, out), (codes[:0], 2, tail, out),
                 (codes.repeat(2), 2, tail, out), (codes, 2, tail[:0], out),
                 (codes, 2, tail.repeat(2), out), (codes, 2, out[-1:], out),
                 (out.view(np.uint8)[-1:], 2, tail, out), (codes, 2, tail.view(np.uint16), out),
                 (codes, 2, tail, out.view(np.uint16)), (codes, 2, tail, out[::-1])]:
        with pytest.raises((BufferError, ValueError)):
            native.decode(*args)
    out.flags.writeable = False
    with pytest.raises((BufferError, ValueError)):
        native.decode(codes, 2, tail, out)
