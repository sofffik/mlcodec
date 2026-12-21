"""Block archive accounting and bit-exact restoration into an ordinary store."""
import gc

import numpy as np
import pytest
import torch

from mlcodec_blocks import BlockArchive
import mlcodec_versions as v


class Weights(torch.nn.Module):
    def __init__(self, n, dtype=torch.float16):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(n, dtype=dtype))
        self.alias = self.w
        self.bias = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))
        self.alpha = torch.nn.Parameter(torch.tensor(1., dtype=torch.float64))


def bits(d):
    return torch.from_numpy(v._ordn(d.view(np.uint16)).view(np.int16)).view(torch.float16)


def check_bits(a, b):
    for key, t in a.state_dict().items():
        raw = lambda x: x.contiguous().reshape(-1).view(torch.uint8)
        assert torch.equal(raw(t), raw(b.state_dict()[key])), key


@pytest.mark.parametrize("numpy_only", [False, True])
def test_widths_and_ragged_tails(monkeypatch, tmp_path, numpy_only):
    if numpy_only:
        monkeypatch.setattr(v, "_native", None)
    monkeypatch.setattr(v, "CH", 2 * v.BLK)
    # Zero, sparse, ±1, ±7, ±127, full 16-bit and final tiny delta.
    d = np.zeros(6 * v.BLK + 3, dtype=np.int16)
    d[v.BLK] = -32768
    for i, lim in enumerate((1, 7, 127, 32767), 2):
        d[i * v.BLK:(i + 1) * v.BLK] = np.resize([lim, -lim], v.BLK)
    d[-3:] = [1, 2, -32768]
    s = v.VersionStore(Weights(d.size))
    w = bits(d)
    s.add("a", dict(w=w, alpha=torch.tensor(-0.0, dtype=torch.float64)))
    s.add(5, dict(w=w, bias=torch.arange(4).float()))
    s.add("unchanged", {})
    s.add_pair("a", 5)
    s.use(5)
    before = s.cache_info()
    archive = BlockArchive.from_store(s)
    assert s.current == 5 and before == s.cache_info()
    info = archive.summary()
    assert all(info["width_counts"][w] > 0 for w in (0, 1, 2, 4, 8, 16))
    assert info["unique_blocks"] == info["duplicate_blocks"] == 6
    assert info["width_counts"][0] == 9
    assert info["blocks"] == 21 and info["index_bytes"] == 84
    assert info["extra_bytes"] == 24
    assert info["archive_bytes"] == sum(info[k + "_bytes"] for k in ("pool", "extra", "index", "metadata"))
    assert info["source_packed_bytes"] == s.memory_bytes()
    limit = max(r["size"] for r in s.versions.values())
    restored = archive.restore(Weights(d.size), cache_bytes=limit)
    assert restored.current is None and not restored.pair_info()
    assert restored.model.w is restored.model.alias
    for name in (5, "a", "unchanged", None):
        s.use(name)
        restored.use(name, verify=True)
        check_bits(restored.model, s.model)
        assert restored.cache_info()["resident_bytes"] <= limit
    path = tmp_path / "normal.mlcv"
    restored.save(path)
    reopened = v.VersionStore.load(Weights(d.size), path)
    reopened.use("a")
    assert torch.equal(reopened.model.w.view(torch.int16), w.view(torch.int16))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_all_bit_patterns_after_source_release(dtype):
    n = 65536
    store = v.VersionStore(Weights(n, dtype))
    expected = torch.arange(-32768, 32768, dtype=torch.int16)
    store.add(0, dict(w=expected.view(dtype)))
    store.add(1, dict(w=expected.flip(0).view(dtype)))
    archive = BlockArchive.from_store(store, names=[0])
    del store
    gc.collect()
    restored = archive.restore(Weights(n, dtype))
    del archive
    gc.collect()
    assert list(restored.versions) == [0]
    restored.use(0)
    assert torch.equal(restored.model.w.view(torch.int16), expected)
    restored.use(None)
    assert not restored.model.w.count_nonzero()


def test_limits_and_wrong_base():
    n = 2 * v.BLK
    store = v.VersionStore(Weights(n))
    store.add("a", dict(w=torch.ones(n), bias=torch.ones(4)))
    store.add("b", dict(w=-torch.ones(n)))
    archive = BlockArchive.from_store(store)
    for limit in [0, -1, True, 2**32, 1.5]:
        with pytest.raises(v.VersionError):
            BlockArchive.from_store(store, max_bytes=limit)
    with pytest.raises(v.VersionError, match="max_unique_blocks"):
        BlockArchive.from_store(store, max_unique_blocks=1)
    size = archive.summary()["archive_bytes"]
    with pytest.raises(v.VersionError, match="max_bytes"):
        BlockArchive.from_store(store, max_bytes=size - 1)
    BlockArchive.from_store(store, max_bytes=size)
    for names in (["absent"], [None], "a", 4):
        with pytest.raises(v.VersionError):
            archive.restore(Weights(n), names=names)
    with pytest.raises(v.VersionError, match="cache"):
        archive.restore(Weights(n), cache_bytes=1)
    wrong = Weights(n)
    wrong.bias.data[0] = -0.0
    for model in (wrong, Weights(n + 1), Weights(n, dtype=torch.bfloat16)):
        with pytest.raises(v.VersionError, match="layout"):
            archive.restore(model)
    restored = archive.restore(Weights(n), names=["b", "b"])
    assert list(restored.versions) == ["b"]
    assert not archive.restore(Weights(n), names=[]).versions


def test_repeated_blocks_save_space_and_random_blocks_can_expand():
    rng = np.random.default_rng(14)
    n = 32 * v.BLK
    store = v.VersionStore(Weights(n))
    a = rng.integers(-32768, 32768, n, dtype=np.int16)
    store.add("dense", dict(w=bits(a)))
    dense = BlockArchive.from_store(store).summary()
    assert dense["archive_bytes"] > dense["source_packed_bytes"]
    for i in range(4):
        store.add(i, dict(w=bits(a)))
    duplicates = BlockArchive.from_store(store).summary()
    assert duplicates["archive_bytes"] < duplicates["source_packed_bytes"] // 4
    assert duplicates["duplicate_blocks"] == 4 * 32
    store.add("zero", {})
    zero = BlockArchive.from_store(store, names=["zero"]).summary()
    assert zero["pool_bytes"] == 0 and zero["width_counts"][0] == 32


def test_mixed_widths_help_even_without_repeated_blocks():
    rng = np.random.default_rng(14)
    store = v.VersionStore(Weights(512 * v.BLK))
    parts = [rng.integers(-lim, lim + 1, 128 * v.BLK, dtype=np.int16)
             for lim in (1, 7, 127, 32767)]
    w = bits(np.concatenate(parts))
    store.add("mixed", {"w": w})
    archive = BlockArchive.from_store(store)
    info = archive.summary()
    assert info["duplicate_blocks"] == 0
    assert all(info["width_counts"][w] == 128 for w in (2, 4, 8, 16))
    assert info["archive_bytes"] < info["source_packed_bytes"]
    restored = archive.restore(Weights(w.numel()))
    restored.use("mixed", verify=True)
    assert torch.equal(restored.model.w.view(torch.int16), w.view(torch.int16))
