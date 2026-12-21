"""Bounded, synchronous batching for requests sharing one VersionStore.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0.
Commercial use requires a separate written licence. See LICENSE.md.
"""
from itertools import islice
from threading import Lock
from weakref import WeakKeyDictionary

if __package__:
    from .mlcodec_versions import VersionStore
else:
    from mlcodec_versions import VersionStore

__all__ = ["VersionBatcher"]

# All batchers attached to the same store share a guard. Keep it outside the
# store so copies made by VersionStore.copy_to() can run independently.
_guards = WeakKeyDictionary()
_registry_lock = Lock()


def _pair_order(store, order):
    """Preserve the last group and use direct pairs only if fewer passes suffice."""
    if (len(order) < 3 or not isinstance(store, VersionStore)
            or store.cache_bytes is None or not store._pairs):
        return order

    def via_base(route):
        # Both orders visit exactly the same groups with the live version
        # first when requested. Only the extra passes through the base differ.
        source = store.current
        extra = 0
        for target in route:
            if (source != target and source is not None and target is not None
                    and frozenset((source, target)) not in store._pairs
                    and store.versions[source]["size"] + store.versions[target]["size"] > store.cache_bytes):
                extra += 1
            source = target
        return extra

    original = via_base(order)
    if not original:
        return order

    # Greedy search within the input window. Break ties by first appearance
    # so numeric names, string names and the base need no shared ordering.
    remaining = dict.fromkeys(order[:-1])
    candidate = []
    source = store.current
    while remaining:
        if source not in remaining:
            source = next((name for name in remaining if frozenset((source, name)) in store._pairs),
                          next(iter(remaining)))
        candidate.append(source)
        del remaining[source]
    candidate.append(order[-1])
    return candidate if via_base(candidate) < original else order


class VersionBatcher:
    """Serve (version, payload) pairs, returning results in input order.

    infer(model, payloads) must finish the batch on the selected weights and
    return one result per payload, in order. Only submit independent requests.
    Pass a finite queue snapshot or an iterable that can supply a whole window.
    route_policy="pairs" can reorder groups to reduce passes through the base
    on a VersionStore with a bounded cache.
    """

    def __init__(self, store, infer, *, lookahead=32, max_batch_size=8, verify=False,
                 route_policy="arrival"):
        for key, value in (("lookahead", lookahead), ("max_batch_size", max_batch_size)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if not callable(infer):
            raise TypeError("infer must be a synchronous callable")
        if not isinstance(route_policy, str) or route_policy not in ("arrival", "pairs"):
            raise ValueError("route_policy must be 'arrival' or 'pairs'")
        self._store = store
        self._infer = infer
        self.lookahead = lookahead
        self.max_batch_size = max_batch_size
        self.verify = verify
        self.route_policy = route_policy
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

        # Start on the live version if possible.
        order = list(groups)
        if store.current in groups:
            order.remove(store.current)
            order.insert(0, store.current)
        if self.route_policy == "pairs":
            order = _pair_order(store, order)
        results = [None] * len(window)
        for name in order:
            changed = store.current != name
            if changed or self.verify:
                store.use(name, verify=self.verify)
                self.switches += int(changed)
            else:
                # A failed switch can invalidate the model even when the
                # requested name still matches the active version.
                require_valid = getattr(getattr(store, "_batch_owner", store), "_require_valid", None)
                if require_valid is not None:
                    require_valid()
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
