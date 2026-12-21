"""Experimental in-memory storage for cold versions with repeated or uneven deltas.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0.
Commercial use requires a separate written licence. See LICENSE.md.
"""
import hashlib
import io
import json
import struct

import numpy as np
import torch

if __package__:
    from . import mlcodec_versions as v
    from .mlcodec_writer import _tensor_chunks
else:
    import mlcodec_versions as v
    from mlcodec_writer import _tensor_chunks

__all__ = ["BlockArchive"]

# Each nonzero block has a width and a literal count. A reference of zero
# represents an all-zero block. Other references are byte offsets plus one.
_HEADER = struct.Struct("<BH")
_MAX_BYTES = 2**32 - 1


def _select(names, available):
    if names is None:
        return list(available)
    if isinstance(names, (str, bytes)):
        raise v.VersionError("names must be a collection of version names")
    try:
        selected = set(names)
    except TypeError as exc:
        raise v.VersionError("names must be a collection of version names") from exc
    if selected.difference(available):
        raise v.VersionError("unknown version in selection")
    return [k for k in available if k in selected]


def _layout(store):
    params = [[k, list(p.shape), str(p.dtype)] for k, p, _, _ in store._layout]
    for key, t in store._base_other.items():
        digest = hashlib.blake2b(digest_size=16)
        for chunk in _tensor_chunks(t):
            digest.update(chunk)
        params.append([key, list(t.shape), str(t.dtype), digest.hexdigest()])
    return [list(store.base_check), params]


def _encode(block, totals):
    if not block.any():
        return b""
    # Widen before abs so -32768 stays outside every narrow range.
    magnitude = np.abs(block.astype(np.int32))
    size, width, escapes = block.nbytes, 16, 0
    for i, (w, limit) in enumerate(v._LIM.items()):
        count = int(np.count_nonzero(magnitude > limit))
        totals[i] += count
        cost = (block.size * w + 7) // 8 + 2 * count
        if cost < size:
            size, width, escapes = cost, w, count
    prefix = _HEADER.pack(width, escapes)
    if width == 16:
        return prefix + block.tobytes()
    codes, _, tail = v._pack_level(block, width, escapes)
    return prefix + codes.tobytes() + tail.tobytes()


def _decode(data, ref, out):
    if not ref:
        out.fill(0)
        return
    width, count = _HEADER.unpack_from(data, ref - 1)
    start = ref - 1 + _HEADER.size
    if width == 16:
        out[:] = np.frombuffer(data, np.int16, out.size, start)
        return
    codes = np.frombuffer(data, np.uint8, (out.size * width + 7) // 8, start)
    tail = np.frombuffer(data, np.int16, count, start + codes.size)
    v._decode_chunk(codes, width, tail, out)


class BlockArchive:
    """A cold, host-only snapshot. Restore selected versions to a normal VersionStore."""

    @classmethod
    def from_store(cls, store, names=None, *, max_bytes=512 << 20, max_unique_blocks=1 << 20):
        """Choose a width per block and share equal encodings across versions."""
        for key, value in (("max_bytes", max_bytes), ("max_unique_blocks", max_unique_blocks)):
            if type(value) is not int or not 1 <= value <= _MAX_BYTES:
                raise v.VersionError(f"{key} must be a positive uint32")
        keys = _select(names, store.versions)
        blocks = (store.n + v.BLK - 1) // v.BLK
        remaining = max_bytes - len(keys) * blocks * 4
        if remaining < 0:
            raise v.VersionError("block index exceeds max_bytes")
        index = np.empty((len(keys), blocks), dtype=np.uint32)
        entries, offsets = [], {}
        widths = dict.fromkeys((0, 1, 2, 4, 8, 16), 0)
        pool_bytes = 0
        extras = io.BytesIO()
        for row, key in enumerate(keys):
            rec = store.versions[key]
            totals = [0] * len(v._LIM)
            col = 0
            for chunk in v._host_chunks(rec, store.n):
                for start in range(0, chunk.size, v.BLK):
                    block = chunk[start:start + v.BLK]
                    data = _encode(block, totals)
                    widths[data[0] if data else 0] += 1
                    ref = 0
                    if data:
                        # Exact key equality handles hash collisions and ragged tails.
                        token = (block.size, data)
                        ref = offsets.get(token)
                        if ref is None:
                            if len(offsets) >= max_unique_blocks:
                                raise v.VersionError("archive exceeds max_unique_blocks")
                            remaining -= len(data)
                            if remaining < 0:
                                raise v.VersionError("block pool exceeds max_bytes")
                            ref = offsets[token] = pool_bytes + 1
                            pool_bytes += len(data)
                    index[row, col] = ref
                    col += 1
            other = []
            for k, t in rec["other"].items():
                remaining -= t.nbytes
                if remaining < 0:
                    raise v.VersionError("extra tensors exceed max_bytes")
                other.append([k, extras.tell()])
                for chunk in _tensor_chunks(t.detach()):
                    extras.write(chunk)
            entries.append(dict(name=key, counts=totals, check=rec["check"],
                                missing=rec["missing"], other=other))

        meta = dict(layout=_layout(store), versions=entries, widths=widths, unique=len(offsets),
                    source_bytes=sum(store.versions[k]["size"] for k in keys))
        header = json.dumps(meta, separators=(",", ":"), allow_nan=False).encode()
        if len(header) > remaining:
            raise v.VersionError("metadata exceeds max_bytes")
        archive = cls()
        archive._header = header
        archive._index = index
        index.flags.writeable = False
        archive._extras = extras.getvalue()
        archive._pool = b"".join(data for _, data in offsets)
        return archive

    def summary(self):
        """Report encoded byte counts, excluding temporary and Python object overhead."""
        meta = json.loads(self._header)
        widths = {int(w): n for w, n in meta["widths"].items()}
        total = len(self._header) + self._index.nbytes + len(self._extras) + len(self._pool)
        return dict(versions=len(meta["versions"]), blocks=self._index.size, width_counts=widths,
                    unique_blocks=meta["unique"], duplicate_blocks=self._index.size - widths[0] - meta["unique"],
                    source_packed_bytes=meta["source_bytes"], index_bytes=self._index.nbytes,
                    pool_bytes=len(self._pool), metadata_bytes=len(self._header),
                    extra_bytes=len(self._extras), archive_bytes=total)

    def _chunks(self, row, n):
        for start in range(0, n, v.CH):
            out = np.empty(min(n - start, v.CH), dtype=np.int16)
            for i in range(0, out.size, v.BLK):
                ref = int(self._index[row, (start + i) // v.BLK])
                _decode(self._pool, ref, out[i:i + v.BLK])
            yield out

    def restore(self, fresh_base, names=None, *, cache_bytes=None, verify=True):
        """Expand chosen entries into ordinary ladders on a fresh matching model."""
        if __package__:
            from .mlcodec_packing import pack_chunks
        else:
            from mlcodec_packing import pack_chunks

        meta = json.loads(self._header)
        rows = {entry["name"]: row for row, entry in enumerate(meta["versions"])}
        keys = _select(names, rows)
        store = v.VersionStore(fresh_base, cache_bytes=cache_bytes)
        if _layout(store) != meta["layout"]:
            raise v.VersionError("block archive requires the same base weights and layout")
        for name in keys:
            row = rows[name]
            entry = meta["versions"][row]
            counts = dict(zip(v._LIM, entry["counts"]))
            rec = pack_chunks(lambda: self._chunks(row, store.n), store.n, counts=counts, cache_bytes=cache_bytes)
            other = {}
            for k, start in entry["other"]:
                p = store._other[k]
                raw = bytearray(memoryview(self._extras)[start:start + p.nbytes])
                t = torch.frombuffer(raw, dtype=p.dtype).reshape(p.shape) if raw else torch.empty_like(p, device="cpu")
                other[k] = t if cache_bytes is not None else t.to(p.device)
            rec.update(other=other, missing=entry["missing"], check=tuple(entry["check"]))
            store._to_device(rec)
            store.versions[name] = rec
            if verify:
                store.use(name, verify=True)
                store.use(None, verify=True)
        return store
