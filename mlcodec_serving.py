"""Choose full inference replicas and direct deltas from a request trace.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0.
Commercial use requires a separate written licence. See LICENSE.md.
"""
import copy
from collections import Counter, defaultdict
from itertools import chain, groupby

import torch

if __package__:
    from .mlcodec_planner import plan_switches
    from .mlcodec_versions import VersionError
else:
    from mlcodec_planner import plan_switches
    from mlcodec_versions import VersionError

__all__ = ["prepare_serving", "ServingPolicy"]


def _tensors(model):
    # Include nonpersistent buffers and count a tied Parameter only once.
    return {id(t): t for t in chain(model.parameters(), model.buffers())}


def _select_replicas(trace, slots, policy):
    if not slots:
        return {}
    visits = Counter(trace)
    if policy == "frequency":
        return dict(visits.most_common(slots))

    chosen = {}
    runs = [name for name, _ in groupby(trace)]
    while len(chosen) < slots and len(runs) > 1:
        # Removing one run saves one switch, plus another if its neighbors
        # merge. Score all possible removals in one pass per replica slot.
        savings = Counter(runs)
        for i in range(1, len(runs) - 1):
            if runs[i - 1] == runs[i + 1]:
                savings[runs[i]] += 1
        # Counter iterates in first-visit order, including for mixed name types.
        best = max(savings, key=lambda k: (savings[k], visits[k]))
        chosen[best] = visits[best]
        runs = [k for k, _ in groupby(k for k in runs if k != best)]
    return chosen


def _next_requests(trace):
    counts = defaultdict(Counter)
    for i in range(1, len(trace)):
        counts[trace[i - 1]][trace[i]] += 1
    predictions = {}
    for source, outcomes in counts.items():
        target, votes = outcomes.most_common(1)[0]
        total = sum(outcomes.values())
        predictions[source] = dict(name=target, confidence=votes / total, observations=total)
    return predictions


def _prefetch_streams(store, target):
    """Stage only missing streams, keeping the live version and existing cache entries."""
    source = store.current
    pair = store._pairs.get(frozenset((source, target)))
    records = (pair,) if pair is not None else (store.versions.get(source), store.versions.get(target))
    cold = [r for r in records if r is not None and "dev" not in r]
    needed = sum(r["size"] for r in cold)
    if not cold:
        return "resident", 0
    if store.cache_bytes is not None and store._used + needed > store.cache_bytes:
        return "cache limit", 0
    for record in cold:
        store._ensure(record)
    return "staged", needed


class ServingPolicy:
    """Single-owner selector created by prepare_serving. Read model after every use()."""

    def __init__(self, store, replicas, report, predictions=None):
        self._store = store
        self._replicas = replicas
        self._report = report
        self._predictions = predictions
        self._pending = None
        if predictions is not None:
            report["prediction"] = dict(hits=0, misses=0, abstentions=0, prefetches=0,
                                        prefetch_bytes=0, prefetch_hits=0, prefetch_misses=0)
        self._active = None
        if store.current in replicas:
            self._active = (store.current, replicas[store.current][0])

    @property
    def _batch_owner(self):
        return self._store

    @property
    def current(self):
        return self._store.current if self._active is None else self._active[0]

    @property
    def model(self):
        return self._store.model if self._active is None else self._active[1]

    @property
    def versions(self):
        return self._store.versions

    @torch.inference_mode()
    def use(self, name, verify=False):
        """Select a resident replica or switch the one mutable working model."""
        self._store._require_valid()
        if self._predictions is not None:
            guess = self._predictions.get(self.current)
        if name in self._replicas:
            model, flat = self._replicas[name]
            if verify and not self._store._matches(name, model, flat):
                if self._active is not None and self._active[0] == name:
                    self._active = None
                raise VersionError(f"replica {name!r} checksum mismatch")
            self._active = (name, model)
        else:
            self._store.use(name, verify=verify)
            self._active = None
        if self._predictions is not None:
            stats = self._report["prediction"]
            if guess is None:
                stats["abstentions"] += 1
            else:
                stats["hits" if guess["name"] == name else "misses"] += 1
            if self._pending is not None:
                stats["prefetch_hits" if self._pending["name"] == name else "prefetch_misses"] += 1
                self._pending = None

    def predict_next(self):
        """Return a copy of the next-request estimate, or None without observations."""
        guess = self._predictions.get(self.current) if self._predictions is not None else None
        return guess.copy() if guess is not None else None

    @torch.inference_mode()
    def prefetch_next(self, *, min_confidence=0.0):
        """Warm a predicted route on an idle worker, without switching or evicting."""
        if type(min_confidence) not in (float, int) or not 0 <= min_confidence <= 1:
            raise VersionError("min_confidence must be a number between 0 and 1")
        guess = self.predict_next()
        size = 0
        if self._predictions is None:
            status = "disabled"
        elif guess is None:
            status = "unseen"
        elif guess["confidence"] < min_confidence:
            status = "low confidence"
        elif guess["name"] in self._replicas:
            status = "replica"
        elif guess["name"] == self._store.current:
            status = "current"
        else:
            status, size = _prefetch_streams(self._store, guess["name"])
            if size:
                stats = self._report["prediction"]
                stats["prefetches"] += 1
                stats["prefetch_bytes"] += size
                self._pending = guess.copy()
        return dict(prediction=guess, status=status, bytes=size)

    def summary(self):
        """Return the planning report with live prediction counters when enabled."""
        report = copy.deepcopy(self._report)
        if self._predictions is not None:
            stats = report["prediction"]
            attempts = stats["hits"] + stats["misses"]
            stats["accuracy"] = stats["hits"] / attempts if attempts else None
        return report


@torch.no_grad()
def prepare_serving(store, history, *, extra_model_bytes=0, max_pairs=2, max_pair_bytes=None,
                    replica_policy="switches", predict_next=False):
    """Choose replicas by switches saved or frequency, then plan pairs on the remaining trace.

    The replica budget counts parameters and registered buffers. The original
    working model and packed streams have separate budgets. None denotes the
    base. Enable predict_next to learn the most common successor to each version.
    Only prepare on an idle eval model.
    """
    if type(extra_model_bytes) is not int or extra_model_bytes < 0:
        raise VersionError("extra_model_bytes must be a nonnegative integer")
    if not isinstance(replica_policy, str) or replica_policy not in ("switches", "frequency"):
        raise VersionError("replica_policy must be 'switches' or 'frequency'")
    if type(predict_next) is not bool:
        raise VersionError("predict_next must be a boolean")
    if any(module.training for module in store.model.modules()):
        raise VersionError("prepare_serving requires an eval model")
    trace = list(history)
    for i, name in enumerate(trace):
        if name is not None and (not isinstance(name, (str, int, float)) or name not in store.versions):
            raise VersionError(f"unknown version at history index {i}: {name!r}")

    model_bytes = sum(t.numel() * t.element_size() for t in _tensors(store.model).values())
    hot = _select_replicas(trace, extra_model_bytes // model_bytes, replica_policy)
    predictions = _next_requests(trace) if predict_next else None
    switches = sum(trace[i] != trace[i - 1] for i in range(1, len(trace)))
    plan = plan_switches(store, (k for k in trace if k not in hot),
                         max_pairs=max_pairs, max_pair_bytes=max_pair_bytes)

    replicas = {}
    start = store.current
    if hot:
        # The PyTorch fallback writes live weights in place, including when
        # the source was constructed inside inference_mode by another caller.
        with torch.inference_mode(store.flat.is_inference() or torch.is_inference_mode_enabled()):
            try:
                for name in hot:
                    store.use(name, verify=True)
                    replicas[name] = store._copy_live(store.device)
            finally:
                store.use(start, verify=True)

    report = dict(model_bytes=model_bytes, extra_model_bytes=extra_model_bytes,
                  replica_policy=replica_policy, history_switches=switches,
                  switches_saved=switches - plan.switches,
                  replica_bytes=len(replicas) * model_bytes, replicas=list(replicas),
                  history_requests=len(trace), history_replica_hits=sum(hot.values()),
                  working_switches=plan.switches, pair_plan=plan.apply(store))
    return ServingPolicy(store, replicas, report, predictions)
