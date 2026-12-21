"""One training thread and one ordered writer for private CPU snapshots.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
from collections import deque
from threading import Condition, Event, Thread, current_thread

import numpy as np

from ._store import check_number, fingerprint


def _same_state(previous, live):
    """Compare raw bits, including signed zero, NaN payloads and Adam counters."""
    if previous.keys() != live.keys():
        return False
    for name, parts in previous.items():
        other = live[name]
        if parts.keys() != other.keys():
            return False
        for key, a in parts.items():
            b = other[key]
            if (a.dtype != b.dtype or a.shape != b.shape
                    or not np.array_equal(a.view(np.uint32), b.view(np.uint32))):
                return False
    return True


class AsyncWriter:
    """Use Replay.async_writer() to create and drain a writer."""

    def __init__(self, run, limit, parent):
        self._run = run
        self._limit = limit
        self._owner = current_thread()
        self._step = run.step
        self._committed = run.step
        self._settings = parent["settings"]
        self._digest = parent["digest"]
        self._last = None
        self._jobs = deque()
        self._condition = Condition()
        self._finished = Event()
        self._closing = False
        self._failure = None
        self._reported = False
        self._recording = False
        self._thread = Thread(target=self._write, name="mlcodec-replay", daemon=True)
        self._thread.start()

    @property
    def step(self):
        """Latest accepted update. It may still be in memory."""
        return self._step

    @property
    def committed_step(self):
        """Latest step committed by this writer, or its starting point."""
        with self._condition:
            return self._committed

    @property
    def pending(self):
        """Updates awaiting commit, including the active write."""
        with self._condition:
            return len(self._jobs)

    def _write(self):
        try:
            self._write_loop()
        finally:
            self._finished.set()

    def _write_loop(self):
        # Keep the active job at the front until the SQLite transaction commits.
        run = self._run
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._jobs or self._closing)
                if not self._jobs:
                    return
                number, prev, update = self._jobs[0]
            try:
                with run._store.transaction(write=True) as db:
                    parent = run._parent(db)
                    node = run._append(db, parent["base"], number, *update)
            except BaseException as exc:
                with self._condition:
                    # prev is the last successfully recorded state. No disk read
                    # or PyTorch call is needed on the failing worker.
                    self._failure = exc, prev
                    self._jobs.clear()
                    self._condition.notify_all()
                return
            with self._condition:
                run._cursor = (number, node)
                self._committed = number
                self._settings = update.settings
                self._jobs.popleft()
                del prev, update
                self._condition.notify_all()

    def _recover(self):
        """Only the owner may restore live tensors and clear gradients."""
        exc, state = self._failure
        self._reported = True
        self._failure = None
        self._last = None
        self._step = self._committed
        try:
            self._run._apply(state, self._settings)
        except BaseException as recovery:
            raise recovery from exc
        raise exc

    def _wait(self, limit):
        if current_thread() is not self._owner:
            raise RuntimeError("use the async writer on its training thread")
        if self._closing or self._reported:
            raise RuntimeError("async writer is closed or failed")
        if self._recording:
            raise RuntimeError("cannot record or flush inside an optimizer update")
        with self._condition:
            self._condition.wait_for(lambda: len(self._jobs) < limit or self._failure is not None)
            failed = self._failure is not None
        if failed:
            self._recover()

    def record(self):
        """Wait for capacity, update once and return the queued step number."""
        self._wait(self._limit)
        self._recording = True
        try:
            return self._record()
        finally:
            self._recording = False

    def _record(self):
        run = self._run
        number = check_number(self.step + 1)
        settings = run._before_update()
        prev, grads, meta = run._rec._capture(full=True)
        if not grads:
            raise RuntimeError("record() needs gradients: call backward() first")
        if self._last is None:
            matches = fingerprint(prev, self.step, self._settings) == self._digest
        else:
            # Share the previous job's private snapshot, never its live tensors.
            matches = _same_state(self._last, prev)
            prev = self._last
        if not matches:
            raise RuntimeError("unrecorded tensor changes: exit async_writer and restore()")
        try:
            update = run._advance(prev, grads, meta)
            if self._submit(number, prev, update):
                return number
        except BaseException:
            if self._step != number:
                run._apply(prev, settings)
            raise
        # A previous write failed while the trainer was computing this update.
        self._recover()

    def _submit(self, number, prev, update):
        job = (number, prev, update)
        with self._condition:
            if self._failure is not None:
                return False
            # Interruption under the lock can still undo the submission.
            # After release the worker owns the update.
            last = self._last
            try:
                self._jobs.append(job)
                self._last = update.state
                self._step = number
                self._condition.notify_all()
            except BaseException:
                if self._jobs and self._jobs[-1] is job:
                    self._jobs.pop()
                self._last, self._step = last, number - 1
                raise
            return True

    def flush(self):
        """Wait for all accepted steps to commit. Propagate any background error."""
        self._wait(1)
        return self.committed_step

    def _close(self):
        with self._condition:
            self._closing = True
            self._condition.notify_all()
        try:
            # Keep the history reserved even if Ctrl+C interrupts this wait.
            self._finished.wait()
        finally:
            self._thread.join()
            self._last = None
            try:
                if self._failure is not None:
                    self._recover()
            finally:
                self._run = None
