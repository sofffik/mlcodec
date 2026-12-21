"""Exercise the fused switch on CPU, CUDA, or the CPU interpreter of Triton."""
import itertools
import os

import numpy as np
import pytest
torch = pytest.importorskip("torch")

import mlcodec_versions as v


def record(delta, width, device):
    """Force a first-level width and pass any escapes to the wider levels."""
    if width == 0:
        return None
    levels = []
    if width == 16:
        levels.append((16, delta.size, torch.from_numpy(delta.view(np.uint8)).to(device), None))
        delta = np.empty(0, np.int16)
    else:
        for w in (1, 2, 4, 8):
            if w >= width:
                codes, offsets, rest = v._pack_level(delta, w)
                levels.append((w, delta.size, torch.from_numpy(codes).to(device),
                               torch.from_numpy(offsets).to(device)))
                delta = rest
    return {"dev": (levels, torch.from_numpy(delta).to(device))}


@pytest.mark.parametrize("backend", ["torch", "triton"])
def test_all_transitions(backend, monkeypatch):
    device = "cpu"
    if backend == "triton":
        if os.environ.get("TRITON_INTERPRET") != "1":
            if not torch.cuda.is_available():
                pytest.skip("needs CUDA or TRITON_INTERPRET=1")
            device = "cuda"
        kernels = pytest.importorskip("_mlcodec_versions_triton")
    # Force multiple fallback chunks, partial bytes, ragged blocks and wraparound.
    monkeypatch.setattr(v, "CH", v.BLK)
    size = 3 * v.BLK + 37
    rng = np.random.default_rng(71)
    base = rng.integers(0, 65536, size, dtype=np.uint16)
    limits = np.array([-32768, -129, -128, -127, -8, -7, -2, -1, 0, 1, 2, 7, 8, 127, 128, 32767], np.int16)
    widths = (0, 1, 2, 4, 8, 16)
    entries = {}
    for side, w in itertools.product((0, 1), widths):
        d = rng.choice(limits, size) if w else np.zeros(size, np.int16)
        ordered = (v._ordn(base).astype(np.int32) + d).astype(np.uint16)
        bits = torch.from_numpy(v._ordn(ordered).view(np.int16)).to(device)
        entries[side, w] = record(d, w, device), bits
    for a, b in itertools.product(widths, repeat=2):
        if a == b == 0:
            continue
        old, start = entries[0, a]
        new, expected = entries[1, b]
        flat = start.clone()
        if backend == "triton":
            kernels.switch(flat, old, new, v.BLK)
        else:
            v._switch(flat, old, new)
        assert torch.equal(flat, expected), (a, b)


def test_switch_does_not_materialize_base(monkeypatch):
    model = torch.nn.Linear(256, 8, bias=False, dtype=torch.float16)
    store = v.VersionStore(model)
    a, b = model.weight.detach().clone(), model.weight.detach().clone()
    a[0, 0] += 1
    b[1, 1] -= 1
    store.add("a", {"weight": a})
    store.add("b", {"weight": b})
    store.use("a")
    calls = []
    real_switch = v._switch

    def observe(flat, before, after):
        calls.append((before is store.versions["a"], after is store.versions["b"]))
        real_switch(flat, before, after)

    monkeypatch.setattr(v, "_switch", observe)
    store.use("b", verify=True)
    store.use("b")
    assert calls == [(True, True)]
    assert torch.equal(model.weight, b)
