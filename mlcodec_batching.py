"""Bounded, synchronous batching for requests sharing one VersionStore.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0.
Commercial use requires a separate written licence. See LICENSE.md.
"""
from itertools import islice
from threading import Lock
from weakref import WeakKeyDictionary

__all__ = ["VersionBatcher"]

# All batchers attached to the same store share a guard. Keep it outside the
# store so copies made by VersionStore.copy_to() can run independently.
_guards = WeakKeyDictionary()
_registry_lock = Lock()


class VersionBatcher:
    """Serve (version, payload) pairs, returning results in input order.

    infer(model, payloads) must finish the batch on the selected weights and
    return one result per payload, in order. Only submit independent requests.
    Pass a finite queue snapshot or an iterable that can supply a whole window.
    """

    def __init__(self, store, infer, *, lookahead=32, max_batch_size=8, verify=False):
        for key, value in (("lookahead", lookahead), ("max_batch_size", max_batch_size)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if not callable(infer):
            raise TypeError("infer must be a synchronous callable")
        self._store = store
        self._infer = infer
        self.lookahead = lookahead
        self.max_batch_size = max_batch_size
        self.verify = verify
        self.switches = self.batches = self.requests = 0
        with _registry_lock:
            # A ServingPolicy and its underlying mutable store share ownership.
            owner = getattr(store, "_batch_owner", store)
            self._guard = _guards.setdefault(owner, Lock())

    def run(self, requests):
        """Collect all results. Use iter_results() for large inputs."""
        return list(self.iter_results(requests))

    def iter_results(self, requests):
        """Finish and emit each fixed-size window before reading the next."""
        source = iter(requests)
        while True:
            window = list(islice(source, self.lookahead))
            if not window:
                return
            if not self._guard.acquire(blocking=False):
                raise RuntimeError("another batch is using this version store")
            try:
                results = self._serve(window)
            finally:
                self._guard.release()
            # A paused consumer must never hold the model lock.
            yield from results
            del window, results

    def _serve(self, window):
        store = self._store
        groups = {}
        for index, item in enumerate(window):
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError(f"expected (version, payload) at window index {index}")
            name, payload = item
            if name is not None and name not in store.versions:
                raise ValueError(f"unknown version {name!r} at window index {index}")
            groups.setdefault(name, []).append((index, payload))

        # Start on the live version if possible. Every other group follows
        # first appearance order, even when names have different types.
        order = list(groups)
        if store.current in groups:
            order.remove(store.current)
            order.insert(0, store.current)
        results = [None] * len(window)
        for name in order:
            if store.current != name:
                store.use(name, verify=self.verify)
                self.switches += 1
            group = groups[name]
            for start in range(0, len(group), self.max_batch_size):
                batch = group[start:start + self.max_batch_size]
                outputs = self._infer(store.model, [payload for _, payload in batch])
                if isinstance(outputs, (str, bytes, dict)):
                    raise TypeError("infer must return one result per request as a sequence")
                # Exhaust lazy outputs before changing weights. Bound iteration
                # even if a buggy callback yields infinitely many results.
                rows = list(islice(outputs, len(batch) + 1))
                if len(rows) != len(batch):
                    raise ValueError("infer must return exactly one result per request")
                if store.current != name:
                    raise RuntimeError("the active version changed during inference")
                for (index, _), row in zip(batch, rows):
                    results[index] = row
                self.batches += 1
                self.requests += len(batch)
        return results
