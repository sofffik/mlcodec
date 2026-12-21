"""Direct pairs replace their two endpoint streams only while in use."""
import pytest

torch = pytest.importorskip("torch")
from mlcodec_versions import VersionError, VersionStore


def weights(name):
    w = torch.ones(4096, dtype=torch.float16)
    bias = torch.zeros(2)
    if name is not None:
        i = "abc".index(name)
        w.view(torch.int16)[i::16] += 1
        w.view(torch.int16)[i] += 300
        if name != "c":
            bias.fill_(i + 1)
    return {"w": w, "bias": bias}


def make_store(limit=None):
    model = torch.nn.Module()
    for key, t in weights(None).items():
        model.register_parameter(key, torch.nn.Parameter(t))
    store = VersionStore(model, cache_bytes=limit)
    for name in "abc":
        store.add(name, weights(name), verify=False)
    return store


def switch(store, name):
    store.use(name, verify=True)
    assert store.current == name
    for key, expected in weights(name).items():
        assert torch.equal(getattr(store.model, key).view(torch.uint8), expected.view(torch.uint8))


def check_cache(store, names, *pairs):
    info = store.cache_info()
    assert set(info["resident_versions"]) == set(names)
    assert set(info["resident_pairs"]) == {p["path"] for p in pairs}
    size = sum(store.info(k)["bytes"] for k in names) + sum(p["bytes"] for p in pairs)
    assert info["resident_bytes"] == size
    if info["limit_bytes"] is not None:
        assert size <= info["limit_bytes"]


# 512 differences between disjoint endpoints, all +/-1 except two literals.
# Fast path uses two bits per weight, four int32 offsets, two int16 literals.
SINGLE = 4096 // 4 + 4 * 4 + 2 * 2
# Compact path adds a one-bit mask and packs only the 512 changes at two bits.
COMPACT = 4096 // 8 + 4 * 4 + 512 // 4 + 4 + 2 * 2


def test_lazy_pair_replaces_only_endpoints_and_reloads_on_demand():
    store = make_store()
    ordinary = sum(store.info(k)["bytes"] for k in "abc")
    switch(store, "a")
    pair = store.add_pair("a", "b")
    assert pair["exclusive"] is True
    assert (pair["levels"], pair["bytes"]) == (1, SINGLE)
    check_cache(store, "abc")
    for name in ["b", "a", "a", "b"]:
        switch(store, name)
        check_cache(store, "c", pair)
    assert store.cache_info()["pair_switches"] == 3
    assert store.memory_bytes() == ordinary
    assert store.cache_info()["packed_bytes"] == ordinary + SINGLE
    switch(store, "c")
    check_cache(store, "bc")
    switch(store, "a")
    check_cache(store, "abc")
    switch(store, "b")
    switch(store, None)
    check_cache(store, "bc")


@pytest.mark.parametrize("limit", [None, SINGLE])
def test_overlapping_pairs_and_removing_the_active_pair(limit):
    store = make_store(limit)
    ab = store.add_pair("a", "b")
    switch(store, "a")
    switch(store, "b")
    bc = store.add_pair("b", "c")
    check_cache(store, "c" if limit is None else "", ab)
    switch(store, "c")
    check_cache(store, "", bc)
    store.remove_pair("a", "b")
    check_cache(store, "", bc)
    switch(store, "b")
    store.remove_pair("c", "b")
    check_cache(store, "")
    assert store.cache_info()["packed_bytes"] == store.memory_bytes()
    assert store.current == "b" and torch.equal(store.model.bias, weights("b")["bias"])
    switch(store, "a")
    check_cache(store, "ab" if limit is None else "a")
    switch(store, None)


@pytest.mark.parametrize("limit,levels,size", [(SINGLE, 1, SINGLE), (COMPACT, 2, COMPACT)])
def test_pair_uses_compact_ladder_only_when_needed(limit, levels, size):
    store = make_store(limit)
    pair = store.add_pair("a", "b")
    assert (pair["levels"], pair["bytes"]) == (levels, size)
    check_cache(store, "")
    switch(store, "b")
    for name in "aba":
        switch(store, name)
        check_cache(store, "", pair)
    assert store.cache_info()["via_base"] == 0
    switch(store, "c")
    check_cache(store, "c")
    assert store.cache_info()["via_base"] == 1


def test_rejected_pair_leaves_live_version_intact():
    store = make_store(COMPACT - 1)
    switch(store, "a")
    before = store.cache_info()
    with pytest.raises(VersionError, match="cache limit"):
        store.add_pair("a", "b")
    with pytest.raises(VersionError, match="exclusive"):
        store.add_pair("a", "b", exclusive="false")
    assert store.cache_info() == before
    switch(store, "a")
    switch(store, None)


def test_failed_verification_releases_pair_and_restores_fp32():
    store = make_store(SINGLE)
    pair = store.add_pair("a", "b")
    switch(store, "a")
    switch(store, "b")
    saved = store.versions["a"]["check"]
    store.versions["a"]["check"] = (-1, -1)
    with pytest.raises(VersionError, match="checksum mismatch"):
        store.use("a", verify=True)
    assert store.current is None
    switch(store, None)
    check_cache(store, "a")
    store.versions["a"]["check"] = saved
    switch(store, "a")
    switch(store, "b")
    check_cache(store, "", pair)


def test_shared_shortcut_keeps_endpoint_streams():
    store = make_store()
    pair = store.add_pair("a", "b", exclusive=False)
    assert pair["exclusive"] is False
    assert (pair["levels"], pair["bytes"]) == (2, COMPACT)
    check_cache(store, "abc", pair)
    for name in ["b", "a", "c", None]:
        switch(store, name)
        check_cache(store, "abc", pair)
    store.remove_pair("b", "a")
    check_cache(store, "abc")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_exclusive_pair_frees_live_allocations():
    model = torch.nn.Module()
    model.w = torch.nn.Parameter(torch.ones(1 << 18, dtype=torch.float16, device="cuda"))
    store = VersionStore(model)
    # Two full-sized deltas against the base, but only one change between them.
    w = torch.zeros_like(model.w, device="cpu")
    store.add("a", {"w": w})
    w[0] = 1
    store.add("b", {"w": w})
    store.use("a")
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    pair = store.add_pair("a", "b")
    store.use("b", verify=True)
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() <= before - model.w.nbytes
    check_cache(store, "", pair)
    assert torch.equal(model.w.cpu(), w)


@pytest.mark.parametrize("limit", [None, SINGLE])
def test_prepared_pair_has_no_uploads_during_alternation(limit, monkeypatch):
    import mlcodec_versions as versions

    store = make_store(limit)
    with pytest.raises(VersionError, match="unknown pair"):
        store.prepare_pair("a", "b")
    pair = store.add_pair("a", "b")
    store.prepare_pair("b", "a")
    switch(store, "b")
    check_cache(store, "c" if limit is None else "", pair)
    with monkeypatch.context() as patch:
        def fail_upload(*args):
            pytest.fail("unexpected copy from host while a pair is warm")

        patch.setattr(versions, "_streams", fail_upload)
        for name in "abab":
            switch(store, name)
    store.prepare_pair("a", "b")
    switch(store, None)


def test_ladder_cost_for_overflowing_offsets():
    from mlcodec_versions import _cost
    assert _cost(2**32, {}, (16,)) == 2**33
