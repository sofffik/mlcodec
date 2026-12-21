"""Version batching tests, including order, bounded input and exclusive ownership."""
from itertools import count, repeat

import pytest

from mlcodec_batching import VersionBatcher


class Store:
    def __init__(self):
        self.model = self
        self.current = None
        self.versions = dict.fromkeys(("A", "B", "C", 0))
        self.calls = []

    def use(self, name, verify=False):
        self.current = name
        self.calls.append((name, verify))


def infer(model, payloads):
    return [(model.current, item) for item in payloads]


def test_six_requests_on_real_weights():
    torch = pytest.importorskip("torch")
    from mlcodec_versions import VersionStore

    model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float16).eval()
    store = VersionStore(model)
    for i, version in enumerate("ABC", 1):
        store.add(version, {"weight": torch.full_like(model.weight, i)})

    @torch.inference_mode()
    def predict(layer, values):
        return layer(torch.tensor(values, dtype=torch.float16).reshape(-1, 1)).flatten().tolist()

    requests = list(zip("ABACBA", range(1, 7)))
    grouped = VersionBatcher(store, predict, lookahead=6, max_batch_size=3, verify=True)
    assert grouped.run(requests) == [1, 4, 3, 12, 10, 6]
    assert (grouped.switches, grouped.batches, grouped.requests) == (3, 3, 6)
    store.use(None)
    fifo = VersionBatcher(store, predict, lookahead=1)
    assert fifo.run(requests) == [1, 4, 3, 12, 10, 6]
    assert fifo.switches == 6


def test_mixed_names_base_first_small_batches_and_order():
    store = Store()
    calls = []

    def capture(model, payloads):
        calls.append((model.current, list(payloads)))
        yield from infer(model, payloads)

    q = VersionBatcher(store, capture, max_batch_size=2, lookahead=6, verify=True)
    requests = [(0, "a"), ("B", "b"), (None, "c"), (0, "d"), (0, "e"), ("B", "f")]
    assert q.run(requests) == requests
    assert calls == [(None, ["c"]), (0, ["a", "d"]), (0, ["e"]), ("B", ["b", "f"])]
    assert store.calls == [(0, True), ("B", True)]
    assert q.run([("C", 7), ("B", 8), (None, 9)]) == [("C", 7), ("B", 8), (None, 9)]
    assert store.calls[-2:] == [("C", True), (None, True)]


def test_bounded_read_ahead_and_no_starvation():
    store = Store()
    q = VersionBatcher(store, infer, lookahead=4, max_batch_size=2)
    read = []

    def requests():
        for i in count():
            read.append(i)
            yield ("C" if i == 1 else "A"), i

    stream = q.iter_results(requests())
    assert next(stream) == ("A", 0)
    assert read == [0, 1, 2, 3]
    assert store.current == "C"  # All four requests completed before reading more.
    assert next(stream) == ("C", 1)
    assert q.run([("B", 5)]) == [("B", 5)]  # Pausing the consumer releases the guard.
    assert [next(stream), next(stream)] == [("A", 2), ("A", 3)]
    assert len(read) == 4
    assert next(stream) == ("A", 4)
    assert len(read) == 8


@pytest.mark.parametrize("size", [0, -1, False, 1.5])
def test_invalid_limits(size):
    for key in ("max_batch_size", "lookahead"):
        with pytest.raises(ValueError, match=key):
            VersionBatcher(Store(), infer, **{key: size})


def test_bad_window_fails_before_switching():
    store = Store()
    q = VersionBatcher(store, infer)
    assert q.run([]) == []
    with pytest.raises(ValueError, match="unknown version"):
        q.run([("A", 1), ("missing", 2)])
    with pytest.raises(ValueError, match="payload"):
        q.run([("A",)])
    assert not store.calls


@pytest.mark.parametrize("bad_result", [[], ["a", "b"], repeat("forever"), "a"])
def test_invalid_output_and_failure_release_guard(bad_result):
    store = Store()
    q = VersionBatcher(store, lambda model, batch: bad_result)
    with pytest.raises((TypeError, ValueError), match="one result per request"):
        q.run([("A", 1), ("B", 2)])
    assert store.current == "A"
    assert VersionBatcher(store, infer).run([("B", 2)]) == [("B", 2)]


def test_nested_batch_cannot_switch_during_lazy_inference():
    store = Store()
    other = VersionBatcher(store, infer)

    def lazy(model, payloads):
        with pytest.raises(RuntimeError, match="another batch"):
            other.run([("C", 100)])
        yield from infer(model, payloads)

    grouped = VersionBatcher(store, lazy)
    assert grouped.run([("A", 1), ("B", 2)]) == [("A", 1), ("B", 2)]
    assert store.calls == [("A", False), ("B", False)]


def test_callback_errors_propagate_and_do_not_run_later_versions():
    store = Store()

    def fail(model, payloads):
        raise LookupError("bad prompt")

    with pytest.raises(LookupError, match="bad prompt"):
        VersionBatcher(store, fail).run([("A", 1), ("B", 2)])
    assert store.calls == [("A", False)]
    assert VersionBatcher(store, infer).run([(None, 0)]) == [(None, 0)]
