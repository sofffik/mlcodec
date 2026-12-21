"""A trace can guide bounded shortcut registration without changing live weights."""
from itertools import combinations

import pytest
import torch

from mlcodec_planner import plan_switches
from mlcodec_versions import VersionError, VersionStore


def make_store(names="abcd", *, cache_bytes=None, larger=None):
    model = torch.nn.Linear(64, 64, bias=False, dtype=torch.float16).eval()
    model.weight.data.fill_(1)
    store = VersionStore(model, cache_bytes=cache_bytes)
    for i, name in enumerate(names):
        weight = model.weight.detach().clone()
        weight.view(torch.int16).flatten()[i::16] += 2 if name == larger else 1
        store.add(name, {"weight": weight}, verify=False)
    return store


def test_read_only_trace_and_idempotent_apply():
    store = make_store(("a", 1.5, "b"))
    store.use("b")
    before = store.model.weight.detach().clone()
    stats = store.cache_info()
    trace = iter([None, "a", "a", 1.5, "a", 1.5, None, "b"])
    plan = plan_switches(store, trace)
    assert plan.switches == 6
    assert plan.max_pair_bytes == store.memory_bytes()
    hot, = plan.candidates
    assert hot.path == ("a", 1.5)
    assert (hot.transitions, hot.consecutive, hot.fallback) == (3, 2, "fused")
    assert store.cache_info() == stats and not store.pair_info()

    report = plan.apply(store)
    assert report["added"][0]["path"] == hot.path
    assert report["prefetched"] is None
    assert report["pair_bytes"] == store.cache_info()["packed_bytes"] - store.memory_bytes()
    assert not store.pair_info()[0]["resident"]
    assert plan.apply(store)["added"] == []
    assert store.cache_info()["resident_bytes"] == stats["resident_bytes"]
    assert store.current == "b" and torch.equal(store.model.weight, before)


def test_rank_by_reuse_after_frequency_and_skip_base_transitions():
    store = make_store()
    plan = plan_switches(store, ["a", "b", None, "b", "a", "c", "d", "c"])
    assert [p.path for p in plan.candidates] == [("c", "d"), ("a", "b")]
    assert [p.consecutive for p in plan.candidates] == [1, 0]
    assert not plan_switches(store, ["a", None, "b", "b", None, "a"]).candidates
    assert not plan_switches(store, "ab", min_transitions=2).candidates
    assert plan_switches(store, "ab", min_transitions=1).candidates


@pytest.mark.parametrize("current,expected", [(None, "a"), ("b", "b"), ("d", "a")])
def test_prefetch_one_shortcut_and_keep_current_endpoint(current, expected):
    store = make_store(cache_bytes=1100)
    store.use(current)
    plan = plan_switches(store, "ababcdc")
    assert plan.candidates[0].fallback == "via_base"
    assert len(plan.apply(store)["added"]) == 2
    report = plan.apply(store, prefetch=True)
    assert report["prefetched"] == (expected, "b" if expected == "a" else "a")
    assert store.current == expected
    assert store.cache_info()["resident_pairs"] == [("a", "b")]
    assert store.cache_info()["resident_versions"] == []
    for name in report["prefetched"][::-1]:
        store.use(name, verify=True)
    assert store.cache_info()["pair_switches"] == 2
    store.use(None, verify=True)


def test_apply_counts_existing_shortcuts_and_retries_cheaper_candidate():
    store = make_store("abcde", larger="b")
    old = store.add_pair("e", "a", exclusive=False)
    before = store.pair_info()[0]
    budget = old["bytes"] + 1100
    plan = plan_switches(store, "ababacdc", max_pairs=2, max_pair_bytes=budget)
    report = plan.apply(store)
    assert report["pair_count"] == 2 and report["pair_bytes"] <= budget
    assert report["added"][0]["path"] == ("c", "d")
    assert report["skipped"][0]["reason"] == "host budget"
    assert store.pair_info()[0] == before
    # A smaller new budget leaves pre-existing shortcuts intact.
    next_plan = plan_switches(store, "ada", max_pairs=1, max_pair_bytes=0)
    again = next_plan.apply(store)
    assert again["pair_count"] == 2 and again["added"] == []
    assert again["skipped"][0]["reason"] == "pair limit"


def test_no_byte_saving_leaves_ordinary_fused_route():
    store = make_store(larger="b")
    report = plan_switches(store, "abab").apply(store, prefetch=True)
    assert report["skipped"][0]["reason"] == "no packed-byte saving"
    assert not store.pair_info() and report["prefetched"] is None
    store.use("a", verify=True)
    store.use("b", verify=True)
    assert store.cache_info()["via_base"] == store.cache_info()["pair_switches"] == 0


def test_oversize_shortcut_leaves_via_base_route():
    store = make_store(cache_bytes=600)
    report = plan_switches(store, "aba").apply(store)
    assert "cache limit" in report["skipped"][0]["reason"]
    assert not store.pair_info()
    store.use("a", verify=True)
    store.use("b", verify=True)
    assert store.cache_info()["via_base"] == 1


def test_limited_probes_even_for_dense_trace(monkeypatch):
    store = make_store("abcdef")
    trace = [name for a, b in combinations(store.versions, 2) for name in (a, b, a, None)]
    calls = []
    original = store.add_pair

    def count(a, b, **options):
        calls.append((a, b))
        return original(a, b, **options)

    monkeypatch.setattr(store, "add_pair", count)
    plan_switches(store, trace, max_pairs=0).apply(store)
    plan_switches(store, trace, max_pair_bytes=0).apply(store)
    assert calls == []
    plan_switches(store, trace, max_pairs=1, max_pair_bytes=600).apply(store)
    assert calls == [("a", "b"), ("a", "c")]
    assert not store.pair_info()
    calls.clear()
    plan_switches(store, trace, max_pairs=100, max_pair_bytes=600).apply(store)
    assert len(calls) <= len(store.versions)


def test_unexpected_pack_failure_undoes_new_pairs(monkeypatch):
    store = make_store()
    store.add_pair("d", "a")
    initial = store.pair_info()
    original = store.add_pair

    def fail_second(a, b, **options):
        if (a, b) == ("c", "d"):
            raise RuntimeError("packing failed")
        return original(a, b, **options)

    monkeypatch.setattr(store, "add_pair", fail_second)
    with pytest.raises(RuntimeError, match="packing failed"):
        plan_switches(store, "abacdc", max_pairs=3, max_pair_bytes=4096).apply(store)
    assert store.pair_info() == initial


@pytest.mark.parametrize("options", [
    {"max_pairs": -1}, {"max_pair_bytes": -2}, {"max_pair_bytes": 1.5},
    {"min_transitions": 0}, {"max_pairs": True},
])
def test_invalid_options(options):
    with pytest.raises(VersionError):
        plan_switches(make_store(), "aba", **options)


def test_unknown_names_and_stale_plan():
    store = make_store()
    with pytest.raises(VersionError, match="history index 2"):
        plan_switches(store, ["a", "b", "unknown"])
    plan = plan_switches(store, "aba")
    with pytest.raises(VersionError, match="prefetch"):
        plan.apply(store, prefetch=1)
    store.add("new", {"weight": store.model.weight.detach().clone()})
    with pytest.raises(VersionError, match="plan again"):
        plan.apply(store)
    assert not store.pair_info()


def test_tie_prefers_transition_requiring_two_passes():
    store = make_store(cache_bytes=1200, larger="d")
    plan = plan_switches(store, "abacdc")
    assert [(x.path, x.fallback) for x in plan.candidates] == [
        (("c", "d"), "via_base"), (("a", "b"), "fused"),
    ]


def test_no_shortcuts_preserves_dense_fallback():
    store = make_store("a")
    weight = torch.full_like(store.model.weight, -1)
    assert store.add("unrelated", {"weight": weight})["ladder"] == "whole"
    report = plan_switches(store, ["a", "unrelated", "a"], max_pair_bytes=0).apply(store)
    assert report["pair_count"] == 0
    store.use("a", verify=True)
    store.use("unrelated", verify=True)
    assert torch.equal(weight, store.model.weight)
