"""Native CPU dispatch must preserve wrapped deltas and reject bad tails before mutation."""
import numpy as np
import pytest

native = pytest.importorskip("_mlcodec_versions_native")
if not hasattr(native, "simd_backend"):
    pytest.skip("rebuild optional CPU extension for SIMD tests", allow_module_level=True)

from mlcodec_versions import _ordn, _pack_level


MODES = ["scalar", "avx2", "avx512"]
AVAILABLE = MODES[:MODES.index(native.simd_backend()) + 1]


def unaligned(array):
    buf = np.empty(array.nbytes + 1, dtype=np.uint8)
    out = buf[1:].view(array.dtype)
    out[:] = array
    return out


@pytest.mark.parametrize("width", [1, 2, 4, 8])
@pytest.mark.parametrize("mode", AVAILABLE + ["auto"])
def test_unaligned_partial_vectors(width, mode):
    # Vary the last block width and include all-escape and no-escape vectors.
    rng = np.random.default_rng(1030)
    bits = np.arange(65536, dtype=np.uint16)
    rng.shuffle(bits)
    delta = rng.integers(-127, 128, bits.size, dtype=np.int16)
    delta[::7] = 0
    delta[::17] = -128
    delta[31::32] = -32768
    delta[:64] = 0
    delta[96:160] = 32767
    for n in (0, 1, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 159,
              1023, 1024, 1025, bits.size):
        codes, _, tail = _pack_level(delta[:n], width)
        if (width * n) % 8:  # set all padding bits to one to catch phantom escapes
            codes[-1] |= np.uint8(255 ^ ((1 << (width * n % 8)) - 1))
        codes, tail = unaligned(codes), unaligned(tail)
        codes.flags.writeable = tail.flags.writeable = False
        original = bits[:n]
        expected = _ordn(_ordn(original) + delta[:n].view(np.uint16))
        weights = unaligned(original)
        decoded = unaligned(np.full(n, 1234, np.int16))
        native.decode(codes, width, tail, decoded, mode)
        np.testing.assert_array_equal(decoded, delta[:n])
        native.apply_delta(weights, codes, width, tail, 1, 1, mode)
        np.testing.assert_array_equal(weights, expected)
        native.apply_delta(weights, codes, width, tail, -1, 1, mode)
        np.testing.assert_array_equal(weights, original)


@pytest.mark.parametrize("width", [1, 2, 4, 8])
@pytest.mark.parametrize("mode", AVAILABLE)
def test_all_code_bytes_in_both_directions(width, mode):
    # Independent little-endian oracle, including every placement of escapes.
    codes = np.arange(256, dtype=np.uint8)
    raw = np.array([(int(b) >> j) & ((1 << width) - 1)
                    for b in codes for j in range(0, 8, width)], dtype=np.int16)
    mask = raw == (128 if width == 8 else (1 << width) - 1)
    values = raw.copy()
    if width == 2:
        values[raw == 2] = -1
    elif width == 4:
        values -= 7
    elif width == 8:
        values[raw >= 128] -= 256
    literals = np.resize(np.array([-32768, 32767, -128, 0, 1], np.int16), mask.sum())
    values[mask] = literals
    output = np.empty_like(values)
    native.decode(codes, width, literals, output, mode)
    np.testing.assert_array_equal(output, values)
    for bad in (literals[:-1], np.append(literals, np.int16(1))):
        with pytest.raises(ValueError, match="escape count"):
            native.decode(codes, width, bad, output, mode)
    bits = np.resize(np.array([0, 32767, 32768, 65535], np.uint16), raw.size)
    weights = bits.copy()
    native.apply_delta(weights, codes, width, literals, 1, 1, mode)
    np.testing.assert_array_equal(weights, _ordn(_ordn(bits) + values.view(np.uint16)))
    native.apply_delta(weights, codes, width, literals, -1, 1, mode)
    np.testing.assert_array_equal(weights, bits)


@pytest.mark.parametrize("width", [1, 2, 4, 8])
@pytest.mark.parametrize("mode", AVAILABLE)
def test_parallel_escape_partitions_and_failure(width, mode):
    n = 2 * (1 << 20) + 1027  # 3 workers and one ragged block
    rng = np.random.default_rng(124)
    bits = rng.integers(0, 65536, n, dtype=np.uint16)
    delta = rng.integers(-1, 2, n, dtype=np.int16)
    delta[:800000] = 0  # first worker consumes no exceptions
    delta[900000::17] = -32768
    delta[-1] = 32767
    codes, _, tail = _pack_level(delta, width)
    weights = bits.copy()
    for bad in (tail[:-1], np.append(tail, np.int16(0))):
        with pytest.raises(ValueError, match="escape count"):
            native.apply_delta(weights, codes, width, bad, 1, 3, mode)
        np.testing.assert_array_equal(weights, bits)
    native.apply_delta(weights, codes, width, tail, 1, 3, mode)
    np.testing.assert_array_equal(weights, _ordn(_ordn(bits) + delta.view(np.uint16)))
    native.apply_delta(weights, codes, width, tail, -1, 2)
    np.testing.assert_array_equal(weights, bits)


def test_invalid_options_leave_weights_unchanged():
    weights = np.zeros(64, np.uint16)
    codes = np.ones(64, np.uint8)
    tail = np.empty(0, np.int16)
    for option in (0, -1, True, 1.0, "2", 257):
        with pytest.raises(ValueError, match="threads"):
            native.apply_delta(weights, codes, 8, tail, 1, option)
    for unsupported in ["invalid"] + [m for m in MODES if m not in AVAILABLE]:
        with pytest.raises(ValueError, match="backend"):
            native.decode(codes, 8, tail, weights.view(np.int16), unsupported)
        with pytest.raises(ValueError, match="backend"):
            native.apply_delta(weights, codes, 8, tail, 1, 1, unsupported)
    assert not weights.any()
