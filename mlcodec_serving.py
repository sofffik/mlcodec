"""Choose full inference replicas and direct deltas from a request trace.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0.
Commercial use requires a separate written licence. See LICENSE.md.
"""
import copy
from collections import Counter
from itertools import chain

import torch

if __package__:
    from .mlcodec_planner import plan_switches
    from .mlcodec_versions import VersionError, _checksum_dev
else:
    from mlcodec_planner import plan_switches
    from mlcodec_versions import VersionError, _checksum_dev

__all__ = ["prepare_serving", "ServingPolicy"]


def _tensors(model):
    # Include nonpersistent buffers and count a tied Parameter only once.
    return {id(t): t for t in chain(model.parameters(), model.buffers())}


class ServingPolicy:
    """Single-owner selector created by prepare_serving. Read model after every use()."""

    def __init__(self, store, replicas, report):
        self._store = store
        self._replicas = replicas
        self._report = report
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
        if name in self._replicas:
            model, flat = self._replicas[name]
            if verify:
                check = self._store.base_check if name is None else self.versions[name]["check"]
                if _checksum_dev(flat) != tuple(check):
                    raise VersionError(f"replica {name!r} checksum mismatch")
            self._active = (name, model)
        else:
            self._store.use(name, verify=verify)
            self._active = None

    def summary(self):
        """Return the planning report. Counts refer to the input trace."""
        return copy.deepcopy(self._report)


@torch.no_grad()
def prepare_serving(store, history, *, extra_model_bytes=0, max_pairs=2, max_pair_bytes=None):
    """Reserve full copies by visit count, then plan pairs on the remaining trace.

    The replica budget counts parameters and registered buffers. The original
    working model and packed streams have separate budgets. None denotes the
    base and ties are broken by first visit. Only prepare on an idle eval model.
    """
    if type(extra_model_bytes) is not int or extra_model_bytes < 0:
        raise VersionError("extra_model_bytes must be a nonnegative integer")
    if any(module.training for module in store.model.modules()):
        raise VersionError("prepare_serving requires an eval model")
    trace = list(history)
    for i, name in enumerate(trace):
        if name is not None and (not isinstance(name, (str, int, float)) or name not in store.versions):
            raise VersionError(f"unknown version at history index {i}: {name!r}")

    model_bytes = sum(t.numel() * t.element_size() for t in _tensors(store.model).values())
    visits = Counter(trace)
    hot = dict(visits.most_common(extra_model_bytes // model_bytes))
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
                  replica_bytes=len(replicas) * model_bytes, replicas=list(replicas),
                  history_requests=len(trace), history_replica_hits=sum(hot.values()),
                  working_switches=plan.switches, pair_plan=plan.apply(store))
    return ServingPolicy(store, replicas, report)
