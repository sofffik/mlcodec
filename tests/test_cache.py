"""Exercise the same device residency policy on CPU and CUDA."""
import pytest
torch = pytest.importorskip("torch")
import mlcodec_versions as v


def base(device="cpu"):
    m = torch.nn.Module()
    m.w = torch.nn.Parameter(torch.arange(4101, dtype=torch.int32).to(torch.bfloat16))
    m.bias = torch.nn.Parameter(torch.ones(3))
    return m.to(device)


def checkpoint(index):
    x = base().w.detach().clone()
    x.view(torch.int16)[index::31] += 2
    return {"w": x, "bias": torch.full((3,), float(index))}


def check(store, index):
    expected = base().state_dict() if index is None else checkpoint(index)
    assert store.current == index
    for name, weight in store.model.named_parameters():
        assert torch.equal(weight.detach().cpu().view(torch.uint8), expected[name].view(torch.uint8))
    info = store.cache_info()
    if info["limit_bytes"]:
        assert info["resident_bytes"] <= info["limit_bytes"]


def test_lru_reuses_recently_touched_versions():
    ref = v.VersionStore(base())
    costs = [ref.add(i, checkpoint(i))["bytes"] for i in (1, 2, 3)]
    store = v.VersionStore(base(), cache_bytes=2 * max(costs))
    for i in (1, 2, 3):
        store.add(i, checkpoint(i), verify=False)
    assert store.cache_info()["resident_bytes"] == 0
    for i in [1, 2, 1, 3]:
        store.use(i, verify=True)
        check(store, i)
    info = store.cache_info()
    assert info["resident_versions"] == [1, 3]
    assert (info["evictions"], info["misses"], info["via_base"]) == (1, 3, 0)
    assert info["resident_bytes"] == costs[0] + costs[2]


def test_one_delta_budget_restores_base_before_eviction():
    limit = v.VersionStore(base()).add(1, checkpoint(1))["bytes"]
    st = v.VersionStore(base(), cache_bytes=limit)
    for i in (1, 2):
        st.add(i, checkpoint(i))
    for i in [1, 2, 1, None]:
        st.use(i, verify=True)
        check(st, i)
    assert st.cache_info()["via_base"] == 2
    for bad in (0, -1, 1.2, True):
        with pytest.raises(v.VersionError):
            v.VersionStore(base(), cache_bytes=bad)
    too_small = v.VersionStore(base(), cache_bytes=limit - 1)
    with pytest.raises(v.VersionError, match="cache limit"):
        too_small.add(1, checkpoint(1))
    assert not too_small.versions
    check(too_small, None)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("native", [True, False])
def test_pair_is_reversible_under_eviction(monkeypatch, device, native, tmp_path):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if not native:
        monkeypatch.setattr(v, "_native", None)
    monkeypatch.setattr(v, "CH", v.BLK)
    model = base(device)
    st = v.VersionStore(model, cache_bytes=2 * model.w.numel())
    for i in (1, 2):
        st.add(i, checkpoint(i))
    st.add(3, {"w": -base().w.detach()})
    st.use(1)
    result = st.add_pair(1, 2)
    assert result["bytes"] <= model.w.nbytes
    check(st, 1)
    for i in (2, 1, 2, None):
        st.use(i, verify=True)
        check(st, i)
    assert st.cache_info()["pair_switches"] == 3
    with pytest.raises(v.VersionError):
        st.add_pair(2, 1)
    st.add_pair(1, 3)
    st.use(1)
    st.use(3, verify=True)
    assert torch.equal(model.w.cpu().view(torch.int16), (-base().w).view(torch.int16))
    assert torch.equal(model.bias.cpu(), base().bias)
    st.use(1, verify=True)
    check(st, 1)
    st.remove_pair(3, 1)
    st.remove_pair(2, 1)
    assert not st.cache_info()["resident_pairs"]
    st.use(None)
    st.add_pair(2, 1)
    path = tmp_path / "versions.mlcv"
    st.save(path)
    # Derived shortcuts are transient. The original file format remains portable.
    restored = v.VersionStore.load(base(device), path, cache_bytes=st.cache_bytes)
    assert restored.cache_info()["packed_bytes"] == st.memory_bytes()
    restored.use(2, verify=True)
    check(restored, 2)


def test_pair_boundaries(monkeypatch):
    monkeypatch.setattr(v, "CH", v.BLK)
    m = torch.nn.Module()
    m.w = torch.nn.Parameter(torch.arange(65536).short().view(torch.float16))
    st = v.VersionStore(m)
    vals = [torch.roll(m.w.detach().clone(), k) for k in [11, 32768]]
    for i, val in enumerate(vals):
        st.add(i, {"w": val})
    st.add_pair(0, 1)
    for i in [0, 1, 0, 1]:
        st.use(i, verify=True)
        assert torch.equal(m.w.view(torch.int16), vals[i].view(torch.int16))


def test_fp32_signed_zero_and_pair_checks():
    m = base()
    with torch.no_grad():
        m.bias.zero_()
    st = v.VersionStore(m)
    st.add("negative", {"bias": torch.full((3,), -0.0)})
    st.add("positive", {"bias": torch.zeros(3)})
    st.add_pair("negative", "positive")
    st.use("negative")
    assert torch.signbit(m.bias).all()
    st.use("positive")
    assert not torch.signbit(m.bias).any()
    for pair in [("positive", None), ("positive", "positive"), ("positive", "missing")]:
        with pytest.raises(v.VersionError):
            st.add_pair(*pair)
    with pytest.raises(v.VersionError):
        st.remove_pair("negative", "other")
