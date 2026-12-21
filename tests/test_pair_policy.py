"""Integration between the automatic sparse policy, device index and eviction."""
import pytest
import torch
import mlcodec_versions as v


def make_store(limit=None, dense=False):
    m = torch.nn.Module()
    m.w = torch.nn.Parameter(torch.ones(128 * v.BLK + 7, dtype=torch.float16))
    m.bias = torch.nn.Parameter(torch.ones(1))
    s = v.VersionStore(m, cache_bytes=limit)
    b = m.w.detach().clone()
    if dense:
        b.view(torch.int16)[::v.BLK] += 1
    else:
        b.view(torch.int16)[7 * v.BLK:8 * v.BLK] += 1
        b[-1] = -1
    s.add("a", {}, verify=False)
    s.add("b", {"w": b, "bias": torch.zeros_like(m.bias)}, verify=False)
    return s, b


@pytest.mark.parametrize("setting", ["auto", False, True])
def test_sparse_policy_and_replica(setting, monkeypatch):
    source, expected = make_store()
    calls = []
    real = v.apply_runs

    def record(*args):
        calls.append(args[2])
        return real(*args)

    monkeypatch.setattr(v, "apply_runs", record)
    source.add_pair("a", "b", sparse=setting)
    source.prepare_pair("a", "b")
    copy = source.copy_to("cpu")
    info, = copy.pair_info()
    assert info["indexed_cuda"] == (setting is True)
    assert info["sparse_cpu"] == (setting is not False)
    if setting is True:
        assert copy._active_pair["block_ids"].tolist() == [7, 128]
    copy.use("b", verify=True)
    assert torch.equal(copy.model.w, expected)
    assert copy.model.bias.item() == 0
    copy.use("a", verify=True)
    assert calls == ([] if setting is False else [1, -1])
    released = copy._active_pair
    copy.use(None)
    assert "block_ids" not in released
    assert source.current == "a"
    if setting is True:
        assert "block_ids" in source._active_pair


def test_dense_reverts_to_normal_path():
    s, b = make_store(dense=True)
    s.add_pair("a", "b")
    info, = s.pair_info()
    assert info["changed_blocks"] == 129 and not info["sparse_cpu"]
    s.prepare_pair("a", "b")
    s.use("b", verify=True)
    assert torch.equal(s.model.w, b)


def test_index_is_optional_under_tight_cache():
    reference, _ = make_store()
    size = reference.add_pair("a", "b", sparse=False)["bytes"]
    s, b = make_store(size)
    with pytest.raises(v.VersionError, match="sparse"):
        s.add_pair("a", "b", sparse="yes")
    s.add_pair("a", "b", sparse=True)
    assert not s.pair_info()[0]["indexed_cuda"]
    s.prepare_pair("a", "b")
    assert s.cache_info()["resident_bytes"] == size
    s.use("b", verify=True)
    assert torch.equal(s.model.w, b)
