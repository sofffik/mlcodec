"""Serving keeps popular weights separate and only switches the remaining model."""
import pytest

torch = pytest.importorskip("torch")
from torch import nn

from mlcodec_batching import VersionBatcher
from mlcodec_serving import prepare_serving
from mlcodec_versions import VersionError, VersionStore


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.ones(4096, dtype=torch.float16))
        self.alias = self.w
        self.bias = nn.Parameter(torch.zeros(1))
        self.register_buffer("shift", torch.tensor([3., 7.]), persistent=False)
        self.view = self.shift

    def forward(self, x):
        return x + self.bias + self.shift[0]


SIZE = 4096 * 2 + 4 + 2 * 4
TRACE = "ABACABACA"  # Remove A to get B -> C -> B -> C.


def make(model=None):
    store = VersionStore((model if model is not None else Model()).eval(), cache_bytes=1100)
    for i, name in enumerate(("A", "B", "C", 0)):
        w = store.model.w.detach().clone()
        w.view(torch.int16)[i::16] += 1
        store.add(name, {"w": w, "bias": torch.tensor([float(i + 1)])}, verify=False)
    return store


def test_replica_hits_leave_working_model_and_lru_untouched():
    store = make()
    store.use("C")
    original = store.model.w.detach().clone()
    policy = prepare_serving(store, iter(TRACE), extra_model_bytes=SIZE, max_pairs=1)
    info = policy.summary()
    assert info["model_bytes"] == info["replica_bytes"] == info["extra_model_bytes"] == SIZE
    assert info["replicas"] == ["A"]
    assert (info["history_requests"], info["history_replica_hits"]) == (9, 5)
    assert info["working_switches"] == 3
    assert info["pair_plan"]["added"][0]["path"] == ("B", "C")
    assert policy.current == store.current == "C"
    assert policy.model is store.model and torch.equal(original, store.model.w)
    before = store.cache_info()
    policy.use("A", verify=True)
    replica = policy.model
    assert replica is not store.model and not replica.training
    assert replica.w is replica.alias and replica.shift is replica.view
    for key in ("w", "bias", "shift"):
        assert getattr(replica, key).data_ptr() != getattr(store.model, key).data_ptr()
    assert policy.current == "A" and store.current == "C"
    assert replica.bias.item() == 1 and store.model.bias.item() == 3
    assert store.cache_info() == before
    for name in ("B", "A", "C", "A", "B"):
        policy.use(name, verify=True)
        assert policy.current == name
        assert policy.model is (replica if name == "A" else store.model)
        assert policy.model.bias.item() == "ABC".index(name) + 1
    assert store.cache_info()["pair_switches"] - before["pair_switches"] == 3
    assert torch.equal(replica.w.view(torch.int16)[::16], original.view(torch.int16)[::16] + 1)
    assert replica.bias.item() == 1


def test_base_and_numeric_names_ties_independent_models_and_restore():
    store = make()
    store.use(0)
    with torch.inference_mode():
        policy = prepare_serving(store, [None, 0, "B", 0, None, "B"],
                                 extra_model_bytes=3 * SIZE - 1)
    assert policy.summary()["replicas"] == [None, 0]
    assert policy.summary()["replica_bytes"] == 2 * SIZE
    assert policy.current == store.current == 0
    numeric = policy.model
    assert numeric is not store.model
    policy.use(None, verify=True)
    base = policy.model
    assert policy.current is None and store.current == 0
    assert base is not numeric and base is not store.model
    assert base.bias.item() == 0 and numeric.bias.item() == 4
    assert base.shift.data_ptr() != numeric.shift.data_ptr()
    policy.use("B")
    assert policy.model is store.model and policy.model.bias.item() == 2
    policy.use(0)
    assert policy.model is numeric and store.current == "B"


@pytest.mark.parametrize("budget", [0, SIZE - 1])
def test_zero_or_small_budget_uses_only_working_model(budget):
    store = make()
    start = store.cache_info()
    policy = prepare_serving(store, TRACE, extra_model_bytes=budget, max_pair_bytes=0)
    assert not policy.summary()["replicas"] and not store.pair_info()
    assert start == store.cache_info()
    for name in TRACE:
        policy.use(name, verify=True)
        assert policy.model is store.model and store.current == name


def test_version_batcher_reads_active_model_for_every_group():
    store = make()
    policy = prepare_serving(store, TRACE, extra_model_bytes=SIZE)
    worker = VersionBatcher(policy, lambda m, xs: m(torch.tensor(xs)).tolist(), verify=True)
    result = worker.run([("A", 0), ("C", 1), ("A", 2), (None, 3), (0, 4)])
    assert result == [4, 7, 6, 6, 11]
    assert worker.switches == 3
    assert policy.current == store.current == 0


def test_bad_input_rejected_before_preparation():
    store = make()
    start = store.cache_info()
    for budget in (False, None, 1.25, -1):
        with pytest.raises(VersionError, match="extra_model_bytes"):
            prepare_serving(store, TRACE, extra_model_bytes=budget)
    for bad in ("unknown", [], float("nan")):
        with pytest.raises(VersionError, match="history index"):
            prepare_serving(store, ["A", bad], extra_model_bytes=SIZE)
    with pytest.raises(VersionError, match="max_pairs"):
        prepare_serving(store, TRACE, extra_model_bytes=SIZE, max_pairs=-1)
    store.model.train()
    with pytest.raises(VersionError, match="eval"):
        prepare_serving(store, TRACE, extra_model_bytes=SIZE)
    assert store.cache_info() == start and store.current is None


def test_setup_failure_restores_start_and_does_not_register_pairs():
    class Uncopyable(Model):
        def __deepcopy__(self, memo):
            return self

    store = make(Uncopyable())
    store.use("C")
    old = store.model.w.detach().clone()
    with pytest.raises(VersionError, match="deepcopy"):
        prepare_serving(store, TRACE, extra_model_bytes=SIZE)
    assert not store.pair_info() and store.current == "C"
    assert torch.equal(old, store.model.w) and store.model.bias.item() == 3


def test_invalid_selection_and_replica_verification_preserve_previous_selection():
    store = make()
    policy = prepare_serving(store, TRACE, extra_model_bytes=SIZE)
    policy.use("A")
    with pytest.raises(VersionError, match="no version"):
        policy.use("no such version")
    assert policy.current == "A"
    policy.model.w.data.zero_()
    policy.use("C")
    with pytest.raises(VersionError, match="checksum"):
        policy.use("A", verify=True)
    assert policy.current == "C" and policy.model is store.model


def test_empty_trace_does_not_copy_unused_versions():
    policy = prepare_serving(make(), [], extra_model_bytes=SIZE)
    assert policy.summary()["replicas"] == []
    assert policy.summary()["working_switches"] == 0


@pytest.mark.parametrize("inference", [True, False])
def test_store_created_in_inference_mode(monkeypatch, inference):
    import mlcodec_versions as v

    with torch.inference_mode():
        store = make()
        store.use("B")
    assert store.flat.is_inference()
    original = v._switch

    def check_torch_write(flat, before, after):
        # Exercise the inference-tensor guard even if the CPU path uses NumPy.
        flat.copy_(flat)
        original(flat, before, after)

    monkeypatch.setattr(v, "_switch", check_torch_write)
    with torch.inference_mode(inference):
        policy = prepare_serving(store, TRACE, extra_model_bytes=SIZE)
        assert store.current == "B"
        for name in ("A", "C", "B"):
            policy.use(name, verify=True)
            assert policy.model.bias.item() == "ABC".index(name) + 1


def test_policy_and_direct_batchers_share_one_store_guard():
    from mlcodec_batching import VersionBatcher

    store = make()
    policy = prepare_serving(store, TRACE, extra_model_bytes=SIZE)
    direct = VersionBatcher(store, lambda model, payloads: payloads)

    def infer(model, payloads):
        with pytest.raises(RuntimeError, match="another batch"):
            direct.run([("C", 123)])
        return payloads

    assert VersionBatcher(policy, infer).run([("A", 1), ("B", 2)]) == [1, 2]
    assert direct.run([("C", 3)]) == [3]
