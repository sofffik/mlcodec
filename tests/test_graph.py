"""Reference byte costs, paths and reversible inference for the CPU graph."""
import gc
from itertools import combinations, product
import weakref

import numpy as np
import pytest
import torch

from mlcodec_graph import VersionGraph
import mlcodec_versions as v


def model(size=65536):
    m = torch.nn.Module()
    m.w = torch.nn.Parameter(torch.ones(size, dtype=torch.float16))
    m.tied = m.w
    return m.eval()


def related(size=65536):
    store = v.VersionStore(model(size))
    states = {None: store.model.w.detach().clone()}
    for i, name in enumerate("ABCD"):
        w = states[None].clone()
        w.view(torch.int16).add_(32)
        w.view(torch.int16)[:32 * i].add_(1)
        store.add(name, {"w": w}, verify=False)
        states[name] = w
    return store, states


def test_minimum_tree_and_best_star(monkeypatch):
    store, states = related()
    store.use("C")
    before = store.cache_info()
    graph = VersionGraph.from_store(store)
    assert store.current == "C" and store.cache_info() == before
    assert graph.current is None and torch.equal(graph.model.w, states[None])
    assert graph.model.w is graph.model.tied
    assert graph.model.w.data_ptr() != store.model.w.data_ptr()
    report = graph.summary()
    assert report["original_bytes"] == 4 * 65792
    assert report["tree_bytes"] == graph.memory_bytes() == 65792 + 3 * 8460
    assert report["best_base"] == graph.best_base == "B"
    assert report["best_star_bytes"] == 65792 + 2 * 8460 + 8468
    assert graph.path(None, "D") == (None, "A", "B", "C", "D")
    assert graph.path("C", "A") == ("C", "B", "A")
    assert graph.path("D", "D") == ("D",)
    assert graph.path(None, None) == (None,)

    seen = []
    switch = v._switch_cpu

    def count(*args, **kwargs):
        seen.append(1)
        return switch(*args, **kwargs)

    monkeypatch.setattr(v, "_switch_cpu", count)
    graph.use("D")
    graph.use("D")
    graph.use("C")
    assert len(seen) == 5
    for a, b in product(states, repeat=2):
        graph.use(a)
        graph.use(b)
        assert graph.current == b and torch.equal(graph.model.w, states[b])
    assert torch.equal(store.model.w, states["C"])


def test_exact_costs_against_independent_repacking(monkeypatch):
    monkeypatch.setattr(v, "CH", v.BLK)
    # Mixed names, odd byte tails, dense and multi-level packed streams.
    store = v.VersionStore(model(4123))
    rng = np.random.default_rng(3)
    states = {None: store.model.w.detach().clone()}
    bits = rng.integers(-32768, 32768, size=store.n, dtype=np.int16)
    for name, stride in [(0, 3), ("B", 7), (1.5, 13), ("D", 17)]:
        w = torch.from_numpy(bits.copy())
        w[::stride] += 1
        w[::107] -= 511
        states[name] = w.view(torch.float16)
        store.add(name, {"w": states[name]}, verify=False)
    graph = VersionGraph.from_store(store)
    costs = {}
    for a, b in combinations(states, 2):
        other = model(store.n)
        other.w.data.copy_(states[a])
        check = v.VersionStore(other)
        cost = check.add("target", {"w": states[b]}, verify=False)["bytes"]
        costs[frozenset((a, b))] = cost
    for row in graph.summary()["stars"]:
        assert row["bytes"] == sum(size for edge, size in costs.items() if row["base"] in edge)
    # Brute-force every tree on these five checkpoints.
    best = float("inf")
    for edges in combinations(costs, len(states) - 1):
        reached = {None}
        for _ in edges:
            for edge in edges:
                if edge & reached:
                    reached.update(edge)
        if len(reached) == len(states):
            best = min(best, sum(costs[e] for e in edges))
    assert graph.memory_bytes() == best
    for name in [0, 1.5, "D", "B", None]:
        graph.use(name)
        assert torch.equal(graph.model.w.view(torch.int16), states[name].view(torch.int16))


@pytest.mark.parametrize("compiled", [True, False])
def test_all_patterns_fp32_extras_and_zero_edges(monkeypatch, compiled):
    if not compiled:
        monkeypatch.setattr(v, "_native", None)
    m = model()
    m.b = torch.nn.Parameter(torch.zeros(5, dtype=torch.bfloat16))
    m.bias = torch.nn.Parameter(torch.zeros(2))
    store = v.VersionStore(m)
    bits = torch.arange(65536, dtype=torch.int32).short().view(torch.float16)
    b = torch.tensor([-32768, 0, 32767, -1, 1], dtype=torch.int16).view(torch.bfloat16)
    bias = torch.tensor([-0.0, 3.5])
    store.add("X", {"w": bits, "b": b, "bias": bias})
    store.add("Y", {"w": bits, "b": b})
    store.add("Z", {"bias": bias})
    store.use("X")
    graph = VersionGraph.from_store(store)
    assert graph.summary()["extra_bytes"] == 24
    assert len([e for e in graph.summary()["edges"] if e["bytes"] == 0]) == 2
    owner = weakref.ref(store)
    del store
    gc.collect()
    assert owner() is None
    for name in ("Z", "Y", "X", "Y", "Z", None):
        graph.use(name)
        w_expected = bits if name in ("X", "Y") else torch.ones_like(bits)
        b_expected = b if name in ("X", "Y") else torch.zeros_like(b)
        extra_expected = bias if name in ("X", "Z") else torch.zeros_like(bias)
        for actual, expected in [(graph.model.w, w_expected), (graph.model.b, b_expected),
                                 (graph.model.bias, extra_expected)]:
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def test_baseline_only_limits_and_verification_rollback():
    graph = VersionGraph.from_store(v.VersionStore(model(5)))
    graph.use(None)
    assert graph.memory_bytes() == 0 and graph.best_base is None
    store, states = related()
    for value in (-1, True, 0, 3, 2.5):
        with pytest.raises(v.VersionError, match="max_versions"):
            VersionGraph.from_store(store, max_versions=value)
    graph = VersionGraph.from_store(store)
    graph.use("B")
    with pytest.raises(v.VersionError, match="unknown"):
        graph.use("missing")
    graph._checks["D"] = (-1, -1)
    with pytest.raises(v.VersionError, match="checksum"):
        graph.use("D")
    assert graph.current == "B" and torch.equal(graph.model.w, states["B"])
