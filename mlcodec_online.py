"""Single-worker request batching with a bounded queue and timed dispatch.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0.
Commercial use requires a separate written licence. See LICENSE.md.
"""
from collections import Counter, deque
from concurrent.futures import Future
from contextlib import nullcontext
from copy import copy
from dataclasses import dataclass
import math
from queue import Full
from threading import Condition, Thread, TIMEOUT_MAX, current_thread
from time import monotonic
from weakref import ref

import torch

if __package__:
    from .mlcodec_batching import VersionBatcher
else:
    from mlcodec_batching import VersionBatcher

__all__ = ["OnlineBatcher"]


def _request_error(exc):
    # A shared exception would collect traceback frames from every caller
    # and could keep the worker, its model and unrelated requests alive.
    try:
        err = copy(exc)
        if err is exc or not isinstance(err, BaseException):
            raise TypeError()
        err.__traceback__ = err.__cause__ = err.__context__ = None
        return err
    except BaseException:
        return RuntimeError(f"inference failed ({type(exc).__name__})")


@dataclass
class _Job:
    name: object
    payload: object
    priority: int
    arrival: float
    future: Future


class OnlineBatcher:
    """Group live requests and give each submitter its own Future.

    infer(model, payloads) completes a same-version batch synchronously.
    max_wait_ms bounds intentional batching delay on an idle worker.
    max_pending counts waiting requests, excluding the single active batch.
    """

    def __init__(self, store, infer, *, max_wait_ms=5, max_batch_size=8, max_pending=256, verify=False):
        if (type(max_wait_ms) not in (float, int) or not 0 <= max_wait_ms < TIMEOUT_MAX * 1000):
            raise ValueError("max_wait_ms must be a finite, nonnegative timeout")
        for key, value in (("max_batch_size", max_batch_size), ("max_pending", max_pending)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
        self._batcher = VersionBatcher(store, infer, lookahead=max_batch_size,
                                       max_batch_size=max_batch_size, verify=verify)
        self._store = store
        self._delay = max_wait_ms / 1000
        self._limit = max_pending
        self._size = max_batch_size
        self._pending = []
        self._cv = Condition()
        self._closed = False
        self._counts = dict(submitted=0, running=0, completed=0, failed=0, cancelled=0, rejected=0,
                            batches=0, switches=0)
        self._wait_total = self._wait_max = 0.0
        self._recent = deque(maxlen=1024)
        # A request Future can live longer than the queue or model.
        owner = ref(self)

        def on_done(future):
            queue = owner()
            if future.cancelled() and queue is not None:
                queue._discard(future)

        self._on_done = on_done
        device = getattr(getattr(store, "_batch_owner", store), "device", None)
        self._stream = (torch.cuda.current_stream(device)
                        if getattr(device, "type", None) == "cuda" else None)
        self._thread = Thread(target=self._work, name="mlcodec-inference", daemon=True)
        self._thread.start()

    def submit(self, name, payload, priority=0):
        """Return a Future without blocking. Raise queue.Full when the queue is full."""
        if type(priority) is not int:
            raise ValueError("priority must be an integer")
        if name is not None and (not isinstance(name, (str, int, float)) or name not in self._store.versions):
            raise ValueError(f"unknown version {name!r}")
        with self._cv:
            if self._closed:
                raise RuntimeError("batcher is closed")
            if len(self._pending) >= self._limit:
                self._counts["rejected"] += 1
                raise Full("version request queue is full")
            future = Future()
            future.add_done_callback(self._on_done)
            self._pending.append(_Job(name, payload, priority, monotonic(), future))
            self._counts["submitted"] += 1
            self._cv.notify()
            return future

    def _discard(self, future):
        with self._cv:
            for i, job in enumerate(self._pending):
                if job.future is future:
                    self._pending.pop(i)
                    self._counts["cancelled"] += 1
                    future.set_running_or_notify_cancel()  # notify concurrent.futures.wait
                    self._cv.notify()
                    break

    def _take(self):
        with self._cv:
            while True:
                if not self._pending:
                    if self._closed:
                        return []
                    self._cv.wait()
                    continue

                now = monotonic()
                remaining = self._pending[0].arrival + self._delay - now
                counts = Counter(job.name for job in self._pending)
                if (not self._closed and remaining > 0 and len(self._pending) < self._limit
                        and max(counts.values()) < self._size):
                    self._cv.wait(remaining)
                    continue

                # Expired jobs outrank priority and retain arrival order. Otherwise
                # prefer high priority, larger groups, then the current weights.
                def rank(job):
                    if job.arrival + self._delay <= now:
                        return (0,)
                    return (1, -job.priority, -counts[job.name], job.name != self._store.current)

                ranked = sorted(self._pending, key=rank)
                name = ranked[0].name
                selected = [job for job in ranked if job.name == name][:self._size]
                tickets = {job.future for job in selected}
                self._pending = [job for job in self._pending if job.future not in tickets]
                batch = [job for job in selected if job.future.set_running_or_notify_cancel()]
                self._counts["cancelled"] += len(selected) - len(batch)
                if not batch:
                    continue
                self._counts["running"] = len(batch)
                for job in batch:
                    wait = (now - job.arrival) * 1000
                    self._recent.append(wait)
                    self._wait_total += wait
                    self._wait_max = max(self._wait_max, wait)
                return batch

    def _work(self):
        while True:
            batch = self._take()
            if not batch:
                return
            self._execute(batch)
            del batch

    def _execute(self, jobs):
        error = None
        try:
            context = torch.cuda.stream(self._stream) if self._stream is not None else nullcontext()
            with torch.inference_mode(), context:
                results = self._batcher.run((job.name, job.payload) for job in jobs)
                if self._stream is not None:
                    self._stream.synchronize()
        except BaseException as exc:
            error = exc
        with self._cv:
            self._counts["running"] = 0
            self._counts["batches"] += 1
            self._counts["switches"] = self._batcher.switches
            self._counts["failed" if error is not None else "completed"] += len(jobs)
        # Completion callbacks can submit more work. Never hold the queue lock here.
        for i, job in enumerate(jobs):
            try:
                if error is None:
                    job.future.set_result(results[i])
                else:
                    job.future.set_exception(_request_error(error))
            except BaseException:
                # A done callback can raise SystemExit after completion.
                # Keep delivering the other requests on this worker.
                if not job.future.done():
                    raise

    def stats(self):
        """Snapshot of counters and queue waits. p95 covers the last 1,024 dispatches."""
        with self._cv:
            recent = sorted(self._recent)
            started = self._counts["submitted"] - self._counts["cancelled"] - len(self._pending)
            return dict(self._counts, pending=len(self._pending), closed=self._closed,
                        idle=not self._pending and not self._counts["running"],
                        mean_wait_ms=self._wait_total / max(1, started),
                        max_wait_ms=self._wait_max,
                        p95_wait_ms=recent[math.ceil(.95 * len(recent)) - 1] if recent else 0.0)

    def close(self, wait=True, cancel_pending=False):
        """Stop accepting requests. Drain or cancel waiting work and let active inference finish."""
        with self._cv:
            self._closed = True
            cancelled = []
            if cancel_pending:
                cancelled, self._pending = self._pending, []
                self._counts["cancelled"] += len(cancelled)
            self._cv.notify_all()
        # Future.cancel() invokes user callbacks. A BaseException from one
        # callback must not strand the rest of the queue or its waiters.
        failure = None
        for job in cancelled:
            try:
                job.future.cancel()
            except BaseException as exc:
                if failure is None:
                    failure = exc
            finally:
                job.future.set_running_or_notify_cancel()
        if wait and current_thread() is not self._thread:
            self._thread.join()
        if failure is not None:
            raise failure

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close(cancel_pending=exc_type is not None)
