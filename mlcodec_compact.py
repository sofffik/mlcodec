"""Keep one base delta and one direct pair for a dedicated CPU worker.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0.
Commercial use requires a separate written licence. See LICENSE.md.
"""
import torch

if __package__:
    from . import mlcodec_versions as v
    from .mlcodec_graph import _difference, _packed_bytes
    from .mlcodec_packing import pack_chunks
else:
    import mlcodec_versions as v
    from mlcodec_graph import _difference, _packed_bytes
    from mlcodec_packing import pack_chunks

__all__ = ["CompactPair"]


def _readonly(array):
    view = array.view()
    view.flags.writeable = False
    return view


def _stream(record, threads):
    """Share only the stable CPU payload. Leave the source cache untouched."""
    levels = tuple((w, n, _readonly(c), _readonly(o)) for w, n, c, o in record["levels"])
    result = dict(levels=levels, top=_readonly(record["top"]), cpu_threads=threads)
    if "runs" in record:
        result["runs"] = _readonly(record["runs"])
    return result


def _pack_direct(left, right, n):
    """Build optional CPU runs during the existing count pass."""
    mask = v._sparse_mask(n)
    scan = True

    def chunks():
        nonlocal scan
        for start, part in zip(range(0, n, v.CH), _difference(left, right, n)):
            if scan:
                v._mark_blocks(mask, start, part)
            yield part
        scan = False

    pair = pack_chunks(chunks, n, single_level=True)
    v._select_blocks(pair, mask, n, "auto")
    return pair


def _tensor_bytes(tensors):
    return sum(t.numel() * t.element_size() for t in tensors)


class CompactPair:
    """Serve the original base and two versions with a single CPU model.

    Construct with CompactPair.from_store(store, a, b). The original store can
    then be released. Finish inference on the current version before switching.
    """

    @classmethod
    @torch.inference_mode(False)
    @torch.no_grad()
    def from_store(cls, store, a, b):
        """Retain the smaller base delta and a single-level A ↔ B difference.

        An existing single-level pair can be used in either orientation. If
        needed, build a new direct stream in chunks without registering it on
        the source. The copy starts on the original base.
        """
        store._require_valid()
        if (any(not isinstance(k, (str, int, float)) or k not in store.versions for k in (a, b))
                or a == b):
            raise v.VersionError("a compact pair needs two different registered versions")
        self = cls()
        self.versions = (a, b)
        self.cpu_threads = store.cpu_threads
        self.device = torch.device("cpu")
        self.anchor = min(self.versions, key=lambda k: _packed_bytes(store.versions[k]))
        self._nodes = (None, self.anchor, b if self.anchor == a else a)
        self._base = _stream(store.versions[self.anchor], self.cpu_threads)

        pair = store._pairs.get(frozenset(self.versions))
        if pair is None or len(pair["levels"]) != 1:
            pair = _pack_direct(store.versions[a], store.versions[b], store.n)
            self._forward = a
        else:
            self._forward = pair["path"][0]
        self._direct = _stream(pair, self.cpu_threads)
        self._original_bytes = (sum(_packed_bytes(store.versions[k]) for k in self.versions)
                                + _packed_bytes(self._direct))

        # Higher-precision snapshots are separate from both packed streams.
        # Include unchanged parameters when explicitly verifying a live model.
        self._checks = {None: tuple(store.base_check)}
        self._extras = {None: {k: t.detach().to("cpu", copy=True)
                               for k, t in store._base_other.items()}}
        for name in self.versions:
            rec = store.versions[name]
            self._checks[name] = tuple(rec["check"])
            self._extras[name] = {k: t.detach().to("cpu", copy=True) for k, t in rec["other"].items()}

        self.model, self._flat = store._copy_live("cpu")
        params = dict(self.model.named_parameters())
        self._other = {key: params[key] for key in self._extras[None]}
        if store.current is not None:
            # The active source may even be a third, unrelated version.
            v._switch(self._flat, store.versions[store.current], None)
            for key, value in self._extras[None].items():
                self._other[key].copy_(value)
        self._verify(None)
        self.current = None
        self._valid = True
        return self

    def memory_bytes(self):
        """Packed bytes of both retained streams, excluding model and extras."""
        return _packed_bytes(self._base) + _packed_bytes(self._direct)

    def summary(self):
        """Logical payload sizes for these two versions and the working model."""
        weights = _tensor_bytes(self.model.parameters())
        buffers = _tensor_bytes(self.model.buffers())
        extras = sum(_tensor_bytes(values.values()) for values in self._extras.values())
        runs = self._direct["runs"].nbytes if "runs" in self._direct else 0
        packed = self.memory_bytes()
        return dict(anchor=self.anchor, anchor_bytes=_packed_bytes(self._base),
                    pair_bytes=_packed_bytes(self._direct), original_bytes=self._original_bytes,
                    packed_bytes=packed, weight_bytes=weights, extra_bytes=extras,
                    buffer_bytes=buffers, run_bytes=runs,
                    total_bytes=weights + buffers + extras + packed + runs)

    def path(self, source, target):
        """Return all visited versions, including both endpoints."""
        for key in (source, target):
            if key is not None and (not isinstance(key, (str, int, float)) or key not in self.versions):
                raise v.VersionError(f"unknown compact version {key!r}")
        i, j = self._nodes.index(source), self._nodes.index(target)
        return self._nodes[i:j + 1] if i <= j else self._nodes[j:i + 1][::-1]

    def _walk(self, route):
        for old, new in zip(route, route[1:]):
            if old is None or new is None:
                edge, forward = self._base, old is None
            else:
                edge, forward = self._direct, old == self._forward
            v._switch(self._flat, None if forward else edge, edge if forward else None)
        source, target = route[0], route[-1]
        # Only the final endpoint needs its extras, even on a two-step walk.
        for key in self._extras[source].keys() | self._extras[target].keys():
            self._other[key].copy_(self._extras[target].get(key, self._extras[None][key]))

    def _verify(self, name):
        if v._checksum_dev(self._flat) != self._checks[name]:
            raise v.VersionError(f"compact version {name!r} checksum mismatch")
        for key, param in self._other.items():
            expected = self._extras[name].get(key, self._extras[None][key])
            if not v._same_bits(param, expected):
                raise v.VersionError(f"compact version {name!r} extra parameter {key!r} mismatch")

    def _require_valid(self):
        if not self._valid:
            raise v.VersionError("invalid compact model state, rebuild from a clean store")

    @torch.no_grad()
    def use(self, name, verify=False):
        """Select a version or None for the original base. Verify even a repeated name."""
        self._require_valid()
        route = self.path(self.current, name)
        if len(route) == 1 and not verify:
            return
        # On failure only a verified rollback makes the model usable again.
        self._valid = False
        if len(route) > 1:
            self._walk(route)
        if verify:
            try:
                self._verify(name)
            except v.VersionError:
                if len(route) > 1:
                    self._walk(route[::-1])
                    self._verify(self.current)
                    self._valid = True
                raise
        self.current = name
        self._valid = True
