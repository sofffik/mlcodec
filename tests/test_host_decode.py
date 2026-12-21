"""Exercise the no-compiler path and device-independent packed stream layout."""
import numpy as np
import pytest
import torch

import mlcodec_versions as v


@pytest.mark.parametrize("widths", [(1,), (2,), (4,), (8,), (1, 2, 4, 8), (4, 8), (16,)])
def test_host_chunks_and_device_offsets(widths, monkeypatch):
    monkeypatch.setattr(v, "_native", None)
    monkeypatch.setattr(v, "CH", v.BLK)
    choices = [-32768, -128, -127, -7, -2, -1, 0, 1, 2, 7, 8, 127, 128, 32767]
    rng = np.random.default_rng(0)
    delta = rng.choice(np.asarray(choices, np.int16), 5 * v.BLK + 13)
    delta[v.BLK:2 * v.BLK] = 0  # empty tail inside a stream with nonempty tails
    tail, levels = delta, []
    for w in widths:
        if w == 16:
            levels.append((w, tail.size, tail.view(np.uint8), np.empty(0, np.int32)))
            tail = np.empty(0, np.int16)
        else:
            far = v._far(tail, w)
            codes, offsets, rest = v._pack_level(tail, w, int(far.sum()))
            expected_offsets = [far[:i].sum() for i in range(0, tail.size, v.BLK)]
            np.testing.assert_array_equal(offsets, expected_offsets)
            np.testing.assert_array_equal(rest, tail[far])
            levels.append((w, tail.size, codes, offsets))
            tail = rest
    rec = dict(levels=levels, top=tail)
    rec["dev"] = v._streams(rec, "cpu")
    # Fail on implicit scalar transfers in the PyTorch fallback.
    with monkeypatch.context() as m:
        for method in ("__bool__", "__int__", "item"):
            m.setattr(torch.Tensor, method, lambda *_: pytest.fail("read a device scalar"))
        decoded = torch.cat(list(v._deltas(rec, delta.size)))
    np.testing.assert_array_equal(decoded.numpy(), delta)
    monkeypatch.setattr(v, "_deltas", lambda *_: pytest.fail("host decoded via PyTorch"))
    chunks = list(v._host_chunks(rec, delta.size))
    assert all(c.size <= v.BLK and c.dtype == np.int16 for c in chunks)
    np.testing.assert_array_equal(np.concatenate(chunks), delta)
    before = torch.from_numpy(rng.integers(-32768, 32768, delta.size, dtype=np.int16))
    result = before.clone()
    v._switch(result, None, rec)
    v._switch(result, rec, None)
    assert torch.equal(result, before)


def test_fallback_analysis_wraps_and_counts_chunks(monkeypatch):
    monkeypatch.setattr(v, "_native", None)
    monkeypatch.setattr(v, "CH", v.BLK)
    bits = np.arange(65536, dtype=np.uint16)
    out = np.empty(bits.size, np.int16)
    stats = v._analyze(np.zeros_like(bits), bits, out, 2**32)
    expected = (bits ^ np.where(bits >= 32768, 32767, 0).astype(np.uint16)).view(np.int16)
    np.testing.assert_array_equal(out, expected)
    weights = (np.arange(bits.size, dtype=np.int64) + 2**32) % 251 + 1
    assert stats == (65535, 65533, 65521, 65281, int(bits.sum()), int((bits * weights).sum()))
