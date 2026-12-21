"""Select direct version pairs from an ordered request trace.

Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0.
Any commercial use needs a written licence (LICENSE.md).
"""
from dataclasses import dataclass, field
from heapq import nlargest
from typing import Optional, Tuple, Union

if __package__:
    from .mlcodec_versions import BLK, VersionError
else:
    from mlcodec_versions import BLK, VersionError


__all__ = ["plan_switches", "SwitchPlan", "PairCandidate"]
Name = Union[str, int, float]


@dataclass(frozen=True)
class PairCandidate:
    """One bidirectional edge, oriented in its first observed direction."""

    path: Tuple[Name, Name]
    transitions: int
    consecutive: int
    endpoint_bytes: int
    fallback: str


def _sizes(store):
    return {name: store.info(name)["bytes"] for name in store.versions}


@dataclass(frozen=True)
class SwitchPlan:
    """A read-only shortlist. Pair sizes are measured only on explicit application."""

    candidates: Tuple[PairCandidate, ...]
    switches: int
    max_pairs: int
    max_pair_bytes: int
    cache_bytes: Optional[int]
    _version_sizes: tuple = field(repr=False)

    def apply(self, store, *, prefetch=False):
        """Register useful shortcuts. Only prefetch=True may change the active model."""
        if type(prefetch) is not bool:
            raise VersionError("prefetch must be a boolean")
        if store.cache_bytes != self.cache_bytes or _sizes(store) != dict(self._version_sizes):
            raise VersionError("versions or cache limit changed, plan again")

        registered = {frozenset(p["path"]): p for p in store.pair_info()}
        used = sum(p["bytes"] for p in registered.values())
        added, skipped = [], []
        # Every packed ladder needs at least a 1-bit stream and block offsets.
        # For tiny models the unpacked 16-bit representation can be smaller.
        smallest = min(2 * store.n, (store.n + 7) // 8 + 4 * ((store.n + BLK - 1) // BLK))
        try:
            for candidate in self.candidates:
                path = candidate.path
                key = frozenset(path)
                if key in registered:
                    continue
                remaining = self.max_pair_bytes - used
                if len(registered) >= self.max_pairs:
                    skipped.append({"path": path, "reason": "pair limit"})
                    continue
                if remaining < smallest:
                    skipped.append({"path": path, "reason": "host budget"})
                    continue
                try:
                    # Exclusive registration is host-only until the first use.
                    pair = store.add_pair(*path, exclusive=True)
                except VersionError as exc:
                    # A pair can exceed the device cache even when each endpoint fits.
                    skipped.append({"path": path, "reason": str(exc)})
                    continue
                size = pair["bytes"]
                if size > remaining or size >= candidate.endpoint_bytes:
                    store.remove_pair(*path)
                    reason = "host budget" if size > remaining else "no packed-byte saving"
                    skipped.append({"path": path, "reason": reason, "bytes": size})
                    continue
                added.append(pair)
                registered[key] = pair
                used += size
        except Exception:
            # Keep previously installed shortcuts if a trial fails unexpectedly.
            for pair in reversed(added):
                store.remove_pair(*pair["path"])
            raise

        prefetched = None
        if prefetch:
            for candidate in self.candidates:
                if frozenset(candidate.path) in registered:
                    a, b = candidate.path
                    prefetched = (b, a) if store.current == b else (a, b)
                    store.prepare_pair(*prefetched)
                    break
        return {"added": added, "skipped": skipped, "prefetched": prefetched,
                "pair_count": len(registered), "pair_bytes": used}


def plan_switches(store, history, *, max_pairs=2, max_pair_bytes=None, min_transitions=2):
    """Rank observed transitions without switching weights or constructing any deltas.

    Both budgets include existing shortcuts. The default host budget equals the
    size of the ordinary deltas. None in the history denotes an actual base visit.
    """
    if max_pair_bytes is None:
        max_pair_bytes = store.memory_bytes()
    for label, value, minimum in (("max_pairs", max_pairs, 0),
                                  ("max_pair_bytes", max_pair_bytes, 0),
                                  ("min_transitions", min_transitions, 1)):
        if type(value) is not int or value < minimum:
            raise VersionError(f"{label} must be an integer >= {minimum}")

    sizes = _sizes(store)
    edges = {}
    switches = 0
    previous = previous_pair = None
    for index, name in enumerate(history):
        if name is not None and (not isinstance(name, (str, int, float)) or name not in sizes):
            raise VersionError(f"unknown version at history index {index}: {name!r}")
        if index and name != previous:
            switches += 1
            if previous is None or name is None:
                previous_pair = None
            else:
                key = frozenset((previous, name))
                # Consecutive reuse avoids entering and leaving an exclusive pair.
                count, consecutive, path = edges.get(key, (0, 0, (previous, name)))
                edges[key] = count + 1, consecutive + (key == previous_pair), path
                previous_pair = key
        previous = name

    def candidates():
        for count, consecutive, path in edges.values():
            if count >= min_transitions:
                total = sizes[path[0]] + sizes[path[1]]
                indirect = store.cache_bytes is not None and total > store.cache_bytes
                yield PairCandidate(path, count, consecutive, total, "via_base" if indirect else "fused")

    # Leave room for rejected trials without constructing every possible pair.
    limit = min(len(sizes), max_pairs * 2)
    shortlist = nlargest(limit, candidates(),
                         key=lambda c: (c.transitions, c.consecutive, c.fallback == "via_base"))
    return SwitchPlan(tuple(shortlist), switches, max_pairs, max_pair_bytes,
                      store.cache_bytes, tuple(sizes.items()))
