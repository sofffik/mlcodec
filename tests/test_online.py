"""Deadline, priority and worker ownership checks with CPU-only models."""
import asyncio
from concurrent.futures import CancelledError, ThreadPoolExecutor, wait
from queue import Full
from threading import Event, get_ident
from time import monotonic

import pytest
import torch

import mlcodec_online
from mlcodec_batching import VersionBatcher
from mlcodec_online import OnlineBatcher


class Store:
    def __init__(self):
        self.model = self
        self.current = None
        self.versions = {"A": 1, "B": 2, 0: 3}
        self.calls = []

    def use(self, name, verify=False):
        self.current = name
        self.calls.append((name, verify))


def infer(model, payloads):
    return [(model.current, x) for x in payloads]


def test_no_need_to_wait_for_the_next_request():
    with OnlineBatcher(Store(), infer, max_wait_ms=12) as worker:
        started = monotonic()
        item = worker.submit("A", 12)
        assert item.result(timeout=3) == ("A", 12)
        assert monotonic() - started >= .009
        stats = worker.stats()
        assert stats["idle"] and stats["completed"] == 1
        assert stats["max_wait_ms"] >= 9
        assert stats["mean_wait_ms"] == stats["p95_wait_ms"] == stats["max_wait_ms"]
    assert worker.stats()["closed"]
    with pytest.raises(RuntimeError, match="closed"):
        worker.submit("A", 1)


def test_immediate_mode_and_base():
    with OnlineBatcher(Store(), infer, max_wait_ms=0) as worker:
        assert worker.submit(0, 45).result(timeout=3) == (0, 45)
        assert worker.submit(None, None).result(timeout=3) == (None, None)
        assert worker.stats()["switches"] == 2


def test_full_matching_batch_runs_early_and_close_drains_other_versions():
    store = Store()
    history = []

    def record(model, values):
        history.append((model.current, values))
        yield from infer(model, values)

    with OnlineBatcher(store, record, max_wait_ms=60_000, max_batch_size=3, verify=True) as worker:
        slow = worker.submit("B", "slow")
        singles = [worker.submit("A", i) for i in range(3)]
        assert [job.result(timeout=3) for job in singles] == [("A", i) for i in range(3)]
        assert not slow.done()
    assert slow.result() == ("B", "slow")
    assert store.calls == [("A", True), ("B", True)]
    assert history == [("A", [0, 1, 2]), ("B", ["slow"])]
    assert worker.stats()["batches"] == 2


def test_oldest_deadline_outranks_a_newer_high_priority_request(monkeypatch):
    now = [100.]
    monkeypatch.setattr(mlcodec_online, "monotonic", lambda: now[0])
    history = []

    def record(model, values):
        history.append((model.current, values))
        return infer(model, values)

    with OnlineBatcher(Store(), record, max_wait_ms=10_000, max_batch_size=8) as worker:
        low = worker.submit("B", "old", priority=-50)
        now[0] += 12
        urgent = worker.submit("A", "urgent", priority=50)
        base = worker.submit(None, "normal")
        higher = worker.submit("A", "higher", priority=60)
        assert low.result(timeout=3) == ("B", "old")
        assert not urgent.done()
    assert history == [("B", ["old"]), ("A", ["higher", "urgent"]), (None, ["normal"])]
    assert [x.result() for x in (urgent, base, higher)] == [
        ("A", "urgent"), (None, "normal"), ("A", "higher")]
    stats = worker.stats()
    assert stats["max_wait_ms"] == stats["p95_wait_ms"] == 12000
    assert stats["mean_wait_ms"] == 3000


def test_queue_pressure_flushes_partial_group():
    with OnlineBatcher(Store(), infer, max_wait_ms=60_000, max_pending=2) as worker:
        a = worker.submit("A", 12)
        b = worker.submit("B", 24, priority=1)
        assert b.result(timeout=3) == ("B", 24)
        assert not a.done()
    assert a.result() == ("A", 12)


def test_backpressure_cancellation_and_shutdown_while_running():
    started, release = Event(), Event()

    def blocked(model, xs):
        started.set()
        assert release.wait(5)
        return infer(model, xs)

    worker = OnlineBatcher(Store(), blocked, max_batch_size=1, max_pending=2)
    active = worker.submit("A", 0)
    try:
        assert started.wait(3)
        assert not active.cancel()
        b = worker.submit("B", 1)
        c = worker.submit("A", 2)
        with pytest.raises(Full):
            worker.submit("B", 3)
        assert b.cancel()
        d = worker.submit(None, 4)
        assert worker.stats()["pending"] == 2
        worker.close(wait=False, cancel_pending=True)
        assert worker.stats()["running"] == 1
        done, pending = wait([b, c, d], timeout=1)
        assert not pending and len(done) == 3
        for ticket in done:
            assert ticket.cancelled()
            with pytest.raises(CancelledError):
                ticket.result()
    finally:
        release.set()
        worker.close()
    assert active.result() == ("A", 0)
    stats = worker.stats()
    assert stats["cancelled"] == 3 and stats["completed"] == 1
    assert stats["submitted"] == 4 and stats["rejected"] == 1 and stats["idle"]


def test_model_failures_and_bad_output_lengths_do_not_kill_worker():
    def fail(model, xs):
        if model.current == "A":
            raise LookupError("bad prompt")
        if model.current == "B":
            return []
        return infer(model, xs)

    with OnlineBatcher(Store(), fail, max_wait_ms=60_000, max_batch_size=2) as worker:
        for name, exc in (("A", LookupError), ("B", ValueError)):
            jobs = [worker.submit(name, i) for i in range(2)]
            for job in jobs:
                with pytest.raises(exc):
                    job.result(timeout=3)
        ok = worker.submit(0, 99)
    assert ok.result() == (0, 99)
    assert worker.stats()["failed"] == 4


def test_real_models_concurrent_submitters_and_same_store_guard():
    from mlcodec_serving import prepare_serving
    from mlcodec_versions import VersionStore

    model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float16).eval()
    store = VersionStore(model)
    for value, name in enumerate(("A", "B", "C"), 1):
        store.add(name, {"weight": torch.full_like(model.weight, value)})
    policy = prepare_serving(store, "ABACBA", extra_model_bytes=2)
    offline = VersionBatcher(store, infer)
    callers = set()

    def predict(m, xs):
        callers.add(get_ident())
        assert torch.is_inference_mode_enabled()
        with pytest.raises(RuntimeError, match="another batch"):
            offline.run([(None, 1)])
        return m(torch.tensor(xs, dtype=torch.float16).reshape(-1, 1)).flatten().tolist()

    requests = [("ABC"[i % 3], i) for i in range(1, 61)]
    with OnlineBatcher(policy, predict, max_wait_ms=25, max_batch_size=8, verify=True) as worker:
        with ThreadPoolExecutor(6) as pool:
            jobs = list(pool.map(lambda args: worker.submit(*args), requests))
    assert [job.result() for job in jobs] == [(1 + "ABC".index(name)) * x for name, x in requests]
    assert len(callers) == 1 and get_ident() not in callers
    assert worker.stats()["completed"] == len(requests)


def test_callbacks_can_submit_and_close_without_deadlock():
    done = Event()
    worker = OnlineBatcher(Store(), infer, max_wait_ms=60_000, max_batch_size=2)
    try:
        job = worker.submit("A", 1)
        jobs = []

        def followup(_):
            jobs.append(worker.submit("B", 3))
            worker.close()
            done.set()

        job.add_done_callback(followup)
        worker.submit("A", 2)
        assert done.wait(3)
        assert jobs[0].result(timeout=3) == ("B", 3)
    finally:
        worker.close()


@pytest.mark.parametrize("key,value", [
    ("max_wait_ms", -1), ("max_wait_ms", float("nan")), ("max_wait_ms", float("inf")),
    ("max_wait_ms", True), ("max_pending", 0), ("max_pending", 1.2), ("max_batch_size", False),
])
def test_invalid_settings(key, value):
    with pytest.raises(ValueError, match=key):
        OnlineBatcher(Store(), infer, **{key: value})


def test_invalid_requests_do_not_consume_a_slot():
    with OnlineBatcher(Store(), infer) as worker:
        with pytest.raises(ValueError, match="unknown version"):
            worker.submit("missing", 1)
        with pytest.raises(ValueError, match="priority"):
            worker.submit(None, 1, priority="rush")
        assert worker.stats()["submitted"] == 0


def test_failed_futures_do_not_share_errors_or_retain_model_frames():
    import gc
    import weakref

    def fail(model, payloads):
        try:
            raise LookupError("inner")
        except LookupError as inner:
            raise ValueError("bad input") from inner

    store = Store()
    owner = weakref.ref(store)
    with OnlineBatcher(store, fail, max_wait_ms=60_000, max_batch_size=2) as worker:
        jobs = [worker.submit("A", i) for i in range(2)]
    errors = [job.exception(timeout=3) for job in jobs]
    assert errors[0] is not errors[1]
    assert all(isinstance(e, ValueError) and str(e) == "bad input" for e in errors)
    del store, worker
    gc.collect()
    assert owner() is None


def test_completion_callback_cannot_strand_another_request():
    def stop(future):
        raise SystemExit()

    with OnlineBatcher(Store(), infer, max_wait_ms=60_000, max_batch_size=2) as worker:
        first = worker.submit("A", 1)
        first.add_done_callback(stop)
        second = worker.submit("A", 2)
        assert second.result(timeout=3) == ("A", 2)
        third = worker.submit("B", 3)
    assert third.result(timeout=3) == ("B", 3)


@pytest.mark.parametrize("error", [asyncio.CancelledError, SystemExit])
@pytest.mark.parametrize("index", [0, 2, 3])
def test_shutdown_notifies_all_waiters_before_reraising_callback_error(error, index):
    def interrupt(_):
        raise error("interrupted")

    worker = OnlineBatcher(Store(), infer, max_wait_ms=60_000, max_batch_size=8)
    jobs = [worker.submit("A", i) for i in range(4)]
    jobs[index].add_done_callback(interrupt)
    try:
        with pytest.raises(error, match="interrupted"):
            worker.close(cancel_pending=True)
        assert not worker._thread.is_alive()
        done, pending = wait(jobs, timeout=1)
        assert not pending and len(done) == 4
        assert all(job.cancelled() for job in jobs)
        stats = worker.stats()
        assert stats["idle"] and stats["closed"] and stats["cancelled"] == 4
    finally:
        worker.close()


def test_shutdown_keeps_first_error_and_allows_reentrant_cancellation():
    worker = OnlineBatcher(Store(), infer, max_wait_ms=60_000, max_batch_size=8)
    jobs = [worker.submit("A", i) for i in range(4)]

    def cancel_other(_):
        assert jobs[2].cancel()
        raise asyncio.CancelledError()

    def stop(_):
        raise SystemExit()

    jobs[0].add_done_callback(cancel_other)
    jobs[1].add_done_callback(stop)
    try:
        with pytest.raises(asyncio.CancelledError):
            worker.close(wait=False, cancel_pending=True)
        assert not wait(jobs, timeout=1).not_done
        assert worker.stats()["cancelled"] == 4
    finally:
        worker.close()
