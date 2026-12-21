"""Check reversible one-level pair updates on CUDA or TRITON_INTERPRET=1."""
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import mlcodec_versions as v


@pytest.fixture
def backend():
    if os.environ.get("TRITON_INTERPRET") == "1":
        device = "cpu"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        pytest.skip("needs CUDA or TRITON_INTERPRET=1")
    return pytest.importorskip("_mlcodec_versions_triton"), device


def _record(delta, widths, active, device):
    levels = []
    for w in widths:
        if w == 16:
            codes = torch.from_numpy(delta.view(np.uint8)).to(device)
            levels.append((16, delta.size, codes, None))
            delta = np.empty(0, np.int16)
        else:
            codes, offsets, rest = v._pack_level(delta, w)
            levels.append((w, delta.size, torch.from_numpy(codes).to(device),
                           torch.from_numpy(offsets).to(device)))
            delta = rest
    return {"dev": (levels, torch.from_numpy(delta).to(device)),
            "block_ids": torch.tensor(active, dtype=torch.int32, device=device)}


def _bits(base, delta, device):
    ordered = (v._ordn(base).astype(np.int32) + delta).astype(np.uint16)
    return torch.from_numpy(v._ordn(ordered).view(np.int16)).to(device)


@pytest.mark.parametrize("width", [1, 2, 4, 8, 16])
def test_sparse_pair_both_directions(backend, monkeypatch, width):
    kernels, device = backend
    monkeypatch.setattr(kernels, "_switch", None)  # no dense launch
    n = 5 * v.BLK + 17
    base = np.random.default_rng(761).integers(0, 65536, n, dtype=np.uint16)
    d = np.zeros(n, np.int16)
    # Skip leading and interior blocks. Exercise nonzero escape offsets and
    # the last packed byte in a partial block.
    d[v.BLK:2 * v.BLK:3] = -129
    d[3 * v.BLK:4 * v.BLK:5] = 1
    d[-11:] = [-32768, -128, -127, -8, -7, -1, 1, 7, 8, 128, 32767]
    rec = _record(d, [width], [1, 3, 5], device)
    start = torch.from_numpy(base.view(np.int16)).to(device)
    flat = start.clone()
    kernels.switch(flat, None, rec, v.BLK)
    assert torch.equal(flat, _bits(base, d, device))
    kernels.switch(flat, rec, None, v.BLK)
    assert torch.equal(flat, start)


def test_empty_grid_never_launches(backend, monkeypatch):
    kernels, device = backend
    monkeypatch.setattr(kernels, "_switch", None)
    monkeypatch.setattr(kernels, "_switch_sparse", None)
    d = np.zeros(v.BLK + 1, np.int16)
    rec = _record(d, [4], [], device)
    flat = torch.ones(d.size, dtype=torch.int16, device=device)
    kernels.switch(flat, None, rec, v.BLK)
    kernels.switch(flat, rec, None, v.BLK)
    assert torch.equal(flat, torch.ones_like(flat))


def test_two_records_and_multilevel_keep_dense_grid(backend, monkeypatch):
    kernels, device = backend
    monkeypatch.setattr(kernels, "_switch_sparse", None)
    x = np.zeros(v.BLK + 3, np.int16)
    y = np.zeros_like(x)
    x[0], y[-1] = -5, 257
    base = np.zeros(x.size, np.uint16)
    flat = _bits(base, x, device)
    left = _record(x, [8], [0], device)
    right = _record(y, [8], [1], device)
    kernels.switch(flat, left, right, v.BLK)
    assert torch.equal(flat, _bits(base, y, device))
    multi = _record(y, [1, 8], [1], device)
    kernels.switch(flat, multi, None, v.BLK)
    assert torch.equal(flat, _bits(base, 0, device))
