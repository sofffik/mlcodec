"""A direct CPU shortcut and one base edge must serve three exact endpoints."""
import gc
from itertools import product
import weakref

import numpy as np
import pytest
import torch

from mlcodec_batching import VersionBatcher
from mlcodec_compact import CompactPair
import mlcodec_versions as v


def model(n=65539):
    m = torch.nn.Module()
    m.w = torch.nn.Parameter(torch.ones(n, dtype=torch.float16))
    m.tied = m.w
    m.bias = torch.nn.Parameter(torch.tensor(0.))
    m.scale = torch.nn.Parameter(torch.tensor([1., 2.]))
    m.register_buffer("indices", torch.arange(3, dtype=torch.int32))
    return m.eval()


def fixture(pair=True):
    s = v.VersionStore(model(), cpu_threads=3)
    base = s.model.w.detach().clone()
    a, b = base.clone(), base.clone()
    a.view(torch.int16)[::101] += 1
    b.view(torch.int16)[:] += 6
    s.add(0, {"w": a, "bias": torch.tensor(-0.)})
    s.add("b", {"w": b, "bias": torch.tensor(3.)})
    if pair:
        s.add_pair("b", 0)  # Opposite direction from the cheaper anchor.
    return s, {None: base, 0: a, "b": b}


@pytest.mark.parametrize("existing", [True, False])
def test_paths_orientations_memory_and_lifetime(existing, monkeypatch):
    s, states = fixture(existing)
    # An unrelated source version can differ in both the flat and extra tensors.
    s.add("other", {"w": -states[None], "scale": torch.tensor([4., 5.])})
    s.use("other")
    before = s.cache_info()
    with torch.inference_mode():
        pair = CompactPair.from_store(s, 0, "b")
    assert s.cache_info() == before and s.current == "other"
    assert torch.equal(s.model.scale, torch.tensor([4., 5.]))
    assert pair.versions == (0, "b") and pair.anchor == 0 and pair.current is None
    assert pair.model.w is pair.model.tied and pair.model.w.data_ptr() != s.model.w.data_ptr()
    assert pair.model.indices.data_ptr() != s.model.indices.data_ptr()
    assert pair.model.bias.data_ptr() != s.model.bias.data_ptr()
    assert pair.path(None, "b") == (None, 0, "b")
    assert pair.path("b", None) == ("b", 0, None)
    assert pair.path("b", 0) == ("b", 0)
    assert pair.path(0, 0) == (0,)
    assert pair.path(None, None) == (None,)
    summary = pair.summary()
    assert summary["anchor_bytes"] == s.info(0)["bytes"]
    assert summary["original_bytes"] - pair.memory_bytes() == s.info("b")["bytes"]
    assert summary["packed_bytes"] == summary["pair_bytes"] + summary["anchor_bytes"]
    assert summary["weight_bytes"] == 2 * s.n + 12
    assert summary["extra_bytes"] == 12 + 4 + 4
    assert summary["buffer_bytes"] == 12 and summary["run_bytes"] == 0
    assert summary["total_bytes"] == 2 * s.n + 12 + 20 + 12 + pair.memory_bytes()
    if existing:
        record = s._pairs[frozenset((0, "b"))]
        assert np.shares_memory(record["levels"][0][2], pair._direct["levels"][0][2])
        assert not pair._direct["levels"][0][2].flags.writeable
        assert summary["pair_bytes"] == record["size"]
    else:
        assert not s.pair_info()
    omitted = weakref.ref(s.versions["b"]["levels"][0][2])
    refs = [weakref.ref(s), weakref.ref(s.model), omitted]
    del s
    gc.collect()
    assert all(ref() is None for ref in refs)

    counts = []
    switch = v._switch

    def track(flat, src, dst):
        counts.append((src or dst)["cpu_threads"])
        return switch(flat, src, dst)

    monkeypatch.setattr(v, "_switch", track)
    for source, target in product(states, repeat=2):
        pair.use(source)
        counts.clear()
        pair.use(target, verify=True)
        assert counts == [3] * (len(pair.path(source, target)) - 1)
        assert pair.current == target
        assert torch.equal(pair.model.w, states[target])
        assert torch.equal(pair.model.scale, torch.tensor([1., 2.]))
        bias = {None: 0., 0: -0., "b": 3.}[target]
        assert pair.model.bias.view(torch.int32).item() == torch.tensor(bias).view(torch.int32).item()


@pytest.mark.parametrize("native", [True, False])
def test_nested_source_pair_is_repacked_for_direct_use(native, monkeypatch):
    if not native:
        monkeypatch.setattr(v, "_native", None)
    monkeypatch.setattr(v, "CH", v.BLK)
    s = v.VersionStore(model())
    a, b = (s.model.w.detach().clone() for _ in range(2))
    b.view(torch.int16)[::10] += 3
    s.add("A", {"w": a})
    s.add("B", {"w": b})
    info = s.add_pair("A", "B", exclusive=False)
    assert info["levels"] > 1
    s.use("B")
    pair = CompactPair.from_store(s, "B", "A")
    assert pair.anchor == "A" and len(pair._direct["levels"]) == 1
    assert s.current == "B" and s.pair_info()[0]["levels"] == info["levels"]
    for target in ("B", None, "A", "B", "A"):
        pair.use(target, verify=True)
        assert torch.equal(pair.model.w, b if target == "B" else a)


@pytest.mark.parametrize("existing", [True, False])
def test_mapped_pair_retains_cpu_ranges_and_batches(tmp_path, existing):
    path = tmp_path / "pair.mlcv"
    s = v.VersionStore(model())
    for i, name in enumerate(("A", "B")):
        w = s.model.w.detach().clone()
        w.view(torch.int16)[-1] += i + 1
        s.add(name, {"w": w})
    if existing:
        s.add_pair("A", "B", sparse=True)
    s.save(path, include_pairs=True)
    source = v.VersionStore.load(model(), path, mapped=True, sparse=True)
    pair = CompactPair.from_store(source, "A", "B")
    del source, s
    gc.collect()
    assert pair.anchor == "A" and pair.summary()["run_bytes"] == 16
    assert "index" not in pair._direct and "dev" not in pair._direct
    worker = VersionBatcher(pair, lambda m, xs: [m.w[-1].view(torch.int16).item() for _ in xs])
    assert worker.run([("A", 1), ("B", 2), (None, 3), ("A", 4)]) == [15361, 15362, 15360, 15361]


def test_whole_stream_wrap_and_bfloat16():
    m = model(65536)
    m.x = torch.nn.Parameter(torch.ones(17, dtype=torch.bfloat16))
    s = v.VersionStore(m)
    bits = torch.arange(65536, dtype=torch.int32).short()
    y = torch.arange(-8, 9, dtype=torch.int16).view(torch.bfloat16)
    s.add("A", {"w": bits.view(torch.float16), "x": y})
    s.add("B", {"w": -torch.ones_like(m.w)})
    s.add_pair("B", "A")
    pair = CompactPair.from_store(s, "A", "B")
    assert pair._direct["levels"][0][0] == 16
    for key in ("A", "B", "A", None):
        pair.use(key, verify=True)
        if key == "A":
            assert torch.equal(pair.model.w.view(torch.int16), bits)
            assert torch.equal(pair.model.x.view(torch.int16), y.view(torch.int16))
        else:
            assert torch.all(pair.model.w == (-1 if key == "B" else 1))
            assert torch.all(pair.model.x == 1)


@pytest.mark.parametrize("field", ["w", "bias", "scale"])
def test_repeated_verification_and_failure_guard(field):
    s, _ = fixture()
    pair = CompactPair.from_store(s, 0, "b")
    pair.use(0)
    with torch.no_grad():
        getattr(pair.model, field).fill_(9)
    with pytest.raises(v.VersionError, match="mismatch"):
        pair.use(0, verify=True)
    with pytest.raises(v.VersionError, match="invalid"):
        pair.use("b")


def test_invalid_inputs_and_verified_rollback():
    s, states = fixture()
    for a, b in [(None, "b"), (0, 0), (0, []), ("bad", "b")]:
        with pytest.raises(v.VersionError, match="different registered"):
            CompactPair.from_store(s, a, b)
    pair = CompactPair.from_store(s, 0, "b")
    for name in ("invalid", [], {}):
        with pytest.raises(v.VersionError, match="unknown"):
            pair.use(name)
    pair._checks["b"] = (-1, -1)
    with pytest.raises(v.VersionError, match="checksum"):
        pair.use("b", verify=True)
    assert pair.current is None and torch.equal(pair.model.w, states[None])
    pair.use(0, verify=True)
    s._invalid = True
    with pytest.raises(v.VersionError, match="invalid"):
        CompactPair.from_store(s, 0, "b")
