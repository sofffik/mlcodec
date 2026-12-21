"""Block skipping must preserve every weight outside the selected runs."""
import numpy as np
import pytest

import mlcodec_sparse as sparse
import mlcodec_versions as v


@pytest.mark.parametrize("values,expected", [
    ([], []),
    ([0] * 9, []),
    ([-32768], [[0, 1]]),
    ([1, -1, 0, 0, 0, -3, 0, 0], [[0, 8]]),
    ([0] * 4 + [1, -1, 0, 0] + [0] * 4 + [-32768], [[4, 8], [12, 13]]),
    ([1] + [0] * 11, [[0, 4]]),
])
def test_build_runs(values, expected):
    runs = sparse.build_runs(np.array(values, dtype=np.int16), block=4)
    assert runs.dtype == np.int64 and runs.shape == (len(expected), 2)
    assert runs.tolist() == expected


@pytest.mark.parametrize("width", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("compiled", [False, True])
def test_apply_selected_blocks(width, compiled, monkeypatch):
    if compiled and not hasattr(v._native, "apply_delta"):
        pytest.skip("optional CPU extension unavailable")
    if not compiled:
        monkeypatch.setattr(v, "_native", None)
    b = v.BLK
    monkeypatch.setattr(sparse, "_CHUNK", 2 * b)
    rng = np.random.default_rng(40)
    d = np.zeros(9 * b + 7, np.int16)
    d[b:3 * b] = rng.integers(-128, 128, 2 * b, dtype=np.int16)
    d[4 * b] = 1
    d[6 * b::3] = -2
    d[[b, 3 * b - 1, 8 * b - 1, 8 * b, -1]] = [-32768, 32767, -129, 129, 300]
    if width == 16:
        codes, offsets, tail = d.view(np.uint8), np.empty(0, np.int32), np.empty(0, np.int16)
    else:
        codes, offsets, tail = v._pack_level(d, width)
    rec = dict(levels=[(width, d.size, codes, offsets)], top=tail, runs=sparse.build_runs(d))

    # Track actual weight slices to distinguish a skipped block from adding zero.
    touched = []

    class Tracked(np.ndarray):
        def __getitem__(self, key):
            touched.append((key.start, key.stop))
            return self.view(np.ndarray)[key]

    base = rng.integers(0, 65536, size=d.size, dtype=np.uint16)
    raw = base.copy()
    expected = v._ordn((v._ordn(base).astype(np.int32) + d).astype(np.uint16))
    for direction, want in [(1, expected), (-1, base)]:
        touched.clear()
        sparse.apply_runs(raw.view(Tracked), rec, direction, v._native, v._decode_chunk)
        np.testing.assert_array_equal(raw, want)
        assert touched == [(b, 3 * b), (4 * b, 5 * b), (6 * b, 8 * b), (8 * b, d.size)]
