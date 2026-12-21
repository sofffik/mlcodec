"""Experimental CPU inference on a minimum spanning tree of packed deltas.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0.
Commercial use requires a separate written licence. See LICENSE.md.
"""
import numpy as np
import torch

if __package__:
    from . import mlcodec_versions as v
    from .mlcodec_packing import choose_ladder, pack_chunks
else:
    import mlcodec_versions as v
    from mlcodec_packing import choose_ladder, pack_chunks

__all__ = ["VersionGraph"]


def _difference(left, right, n):
    # Ordered weight patterns live in Z/(2**16). Therefore subtracting two
    # base-relative streams directly also works across signed wraparound.
    for old, new in zip(v._host_chunks(left, n), v._host_chunks(right, n)):
        yield np.subtract(new, old, dtype=np.int16)


def _estimate(left, right, n):
    counts = dict.fromkeys(v._LIM, 0)
    for chunk in _difference(left, right, n):
        magnitude = np.abs(chunk.astype(np.int32))
        for width, limit in v._LIM.items():
            counts[width] += int(np.count_nonzero(magnitude > limit))
    if counts[1] == 0:
        return 0, counts
    ladder = choose_ladder(n, counts)
    return int(v._cost(n, counts, ladder)), counts


def _packed_bytes(record):
    if record is None:
        return 0
    return record["top"].nbytes + sum(c.nbytes + o.nbytes for _, _, c, o in record["levels"])


def _root_record(rec):
    # The original store also owns extras, cache state and possibly CUDA
    # tensors. Share just the packed CPU data for an original-base edge.
    levels = rec["levels"]
    width, _, codes, _ = levels[0]
    if width == 1 and (levels[1][1] if len(levels) > 1 else rec["top"].size) == 0:
        return None
    if width == 16 and not np.any(codes):
        return None
    return dict(levels=levels, top=rec["top"], ladder=rec["ladder"])


def _tree(store, names):
    """Prim's algorithm, retaining only the cheapest incoming edge per unseen node."""
    totals = dict.fromkeys((None,) + names, 0)
    parent, edges, pending = {}, {}, {}
    for name in names:
        size = _packed_bytes(_root_record(store.versions[name]))
        totals[None] += size
        totals[name] += size
        pending[name] = (size, None, None)

    while pending:
        # Dict insertion order breaks ties without comparing mixed name types.
        child = min(pending, key=lambda k: pending[k][0])
        size, source, counts = pending.pop(child)
        parent[child] = source
        record = store.versions[child]
        if size == 0:
            edges[child] = None  # A zero-cost edge can still change FP32 extras.
        elif source is None:
            edges[child] = _root_record(record)
        else:
            left = store.versions[source]
            edge = pack_chunks(lambda: _difference(left, record, store.n), store.n, counts=counts)
            if _packed_bytes(edge) != size:
                raise v.VersionError("estimated graph edge size differs from its packed size")
            edges[child] = edge

        # Every unordered pair is evaluated once. The cost of an edge and
        # its inverse agree because each ladder's literal range is symmetric.
        for dest, (best, _, _) in pending.items():
            cost, counts = _estimate(record, store.versions[dest], store.n)
            totals[child] += cost
            totals[dest] += cost
            if cost < best:
                pending[dest] = cost, child, counts
    return parent, edges, totals


class VersionGraph:
    """One independent CPU working model and a reversible tree over selected versions.

    Construct with VersionGraph.from_store(). Use one inference owner and
    leave all parameter writes to use(). The source store can be released.
    """

    @classmethod
    @torch.inference_mode(False)
    @torch.no_grad()
    def from_store(cls, store, *, max_versions=32):
        """Build the exact tree on the original base and all registered versions.

        Pair scoring is quadratic. Limit the candidates with VersionStore.load(names=...)
        or explicitly raise the default cap. The source model must support deepcopy.
        """
        if type(max_versions) is not int or max_versions <= 0:
            raise v.VersionError("max_versions must be a positive integer")
        if len(store.versions) > max_versions:
            raise v.VersionError("too many versions for max_versions, select a smaller subset or raise the cap")
        graph = cls()
        graph.versions = tuple(store.versions)
        graph._parents, graph._edges, graph._stars = _tree(store, graph.versions)
        for rec in graph._edges.values():
            if rec is not None:
                rec["cpu_threads"] = store.cpu_threads
        graph._original_bytes = store.memory_bytes()
        graph._checks = {None: tuple(store.base_check)}
        graph._extras = {None: {}}
        for name, rec in store.versions.items():
            graph._checks[name] = tuple(rec["check"])
            graph._extras[name] = {k: t.detach().to("cpu", copy=True) for k, t in rec["other"].items()}
        keys = {k for extra in graph._extras.values() for k in extra}
        graph._extras[None] = {k: store._base_other[k].to("cpu", copy=True) for k in keys}

        graph.model, graph._flat = store._copy_live("cpu")
        params = dict(graph.model.named_parameters())
        graph._other = {k: params[k] for k in keys}
        if store.current is not None:
            v._switch_cpu(graph._flat, store.versions[store.current], None)
            graph._restore_extras(None)
        if v._checksum_dev(graph._flat) != graph._checks[None]:
            raise v.VersionError("graph base checksum mismatch")
        graph.current = None
        return graph

    @property
    def best_base(self):
        """Name minimizing total direct packed bytes. None denotes the original base."""
        return min(self._stars, key=self._stars.get)

    def memory_bytes(self):
        """Total packed tree payload, excluding extras, model and scratch space."""
        return sum(_packed_bytes(r) for r in self._edges.values())

    def summary(self):
        """Report byte counts for the original store, direct stars and tree."""
        return dict(original_bytes=self._original_bytes, tree_bytes=self.memory_bytes(),
                    best_base=self.best_base, best_star_bytes=self._stars[self.best_base],
                    extra_bytes=sum(t.numel() * t.element_size()
                                    for values in self._extras.values() for t in values.values()),
                    stars=[dict(base=k, bytes=size) for k, size in self._stars.items()],
                    edges=[dict(parent=self._parents[name], child=name, bytes=_packed_bytes(rec))
                           for name, rec in self._edges.items()])

    def _ancestors(self, name):
        if name is not None and name not in self._parents:
            raise v.VersionError(f"unknown graph version {name!r}")
        nodes = [name]
        while nodes[-1] is not None:
            nodes.append(self._parents[nodes[-1]])
        return nodes

    def path(self, source, target):
        """Return the unique route including both endpoints and any common ancestor."""
        left, right = self._ancestors(source), self._ancestors(target)
        while len(left) > 1 and len(right) > 1 and left[-2] == right[-2]:
            left.pop()
            right.pop()
        return tuple(left + right[-2::-1])

    def _step(self, old, new):
        if old is not None and self._parents[old] == new:
            before, after = self._edges[old], None
        else:
            before, after = None, self._edges[new]
        if before is not None or after is not None:
            v._switch_cpu(self._flat, before, after)

    def _restore_extras(self, name):
        for key, param in self._other.items():
            param.copy_(self._extras[name].get(key, self._extras[None][key]))

    @torch.no_grad()
    def use(self, name, verify=True):
        """Walk from the active node to name and restore its full extra tensors."""
        route = self.path(self.current, name)
        for old, new in zip(route, route[1:]):
            self._step(old, new)
        if verify and v._checksum_dev(self._flat) != self._checks[name]:
            for new, old in zip(reversed(route), reversed(route[:-1])):
                self._step(new, old)
            raise v.VersionError(f"graph version {name!r} checksum mismatch")
        self._restore_extras(name)
        self.current = name
