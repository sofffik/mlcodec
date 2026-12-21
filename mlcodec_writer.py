"""Stream MLCVERS1 archives into a temporary file beside the destination.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0.
Commercial use requires a separate written licence. See LICENSE.md.
"""
import hashlib
import json
import os
import stat
import struct
import tempfile

import numpy as np
import torch

if __package__:
    from .mlcodec_versions import FORMAT, MAGIC, VersionError
else:
    from mlcodec_versions import FORMAT, MAGIC, VersionError


_CHUNK_BYTES = 4 << 20
_HOLE_BYTES = 64 << 10


def _metadata(rec, **fields):
    levels = [[w, n, c.size, o.size] for w, n, c, o in rec["levels"]]
    other = [[k, str(t.dtype).replace("torch.", ""), list(t.shape), t.numel() * t.element_size()]
             for k, t in rec.get("other", {}).items()]
    size = sum(c.nbytes + o.nbytes for _, _, c, o in rec["levels"]) + rec["top"].nbytes
    size += sum(item[-1] for item in other)
    return dict(fields, levels=levels, top=int(rec["top"].size), other=other,
                bytes=size, digest="0" * 32)


def _tensor_chunks(t):
    """Transfer bounded C-order slices, even for a transposed CUDA tensor."""
    if not t.numel():
        return
    limit = max(1, _CHUNK_BYTES // t.element_size())
    if t.is_contiguous():
        t = t.view(-1)
    row = t.numel() // t.size(0)
    if row > limit:
        for i in range(t.size(0)):
            yield from _tensor_chunks(t[i])
        return
    step = limit // row
    for i in range(0, t.size(0), step):
        flat = t[i:i + step].cpu().contiguous().view(-1)
        # PyTorch permits a non-unit stride for a contiguous singleton.
        if flat.stride(0) != 1:
            flat = flat.clone(memory_format=torch.contiguous_format)
        yield flat.view(torch.uint8).numpy()


def _base_manifest(store):
    """Supplement the original flat 16-bit layout with shapes, ties and extra weights."""
    shapes, aliases, first = {}, {}, {}
    for name, p in store.model.named_parameters(remove_duplicate=False):
        primary = first.setdefault(id(p), name)
        if name == primary:
            shapes[name] = list(p.shape)
        else:
            aliases[name] = primary

    # A version may leave an extra tensor unchanged, in which case the
    # original archive contains no record of that parameter at all.
    other = {}
    for name, tensor in store._base_other.items():
        digest = hashlib.blake2b(digest_size=16)
        for part in _tensor_chunks(tensor):
            digest.update(part)
        other[name] = [str(tensor.dtype).replace("torch.", ""), digest.hexdigest()]
    return dict(shapes=shapes, aliases=aliases, other=other)


def _parts(rec):
    for _, _, codes, offsets in rec["levels"]:
        yield codes
        yield offsets
    yield rec["top"]
    for t in rec.get("other", {}).values():
        yield from _tensor_chunks(t.detach())


def _write_bytes(f, chunk):
    if len(chunk) and f.write(chunk) != len(chunk):
        raise OSError("short write in version payload")


def _write_sparse(f, chunk):
    """Coalesce zero blocks within one chunk. Only seek in a fresh file."""
    data = np.frombuffer(chunk, dtype=np.uint8)
    stop = len(data) // _HOLE_BYTES * _HOLE_BYTES
    used = data[:stop].reshape(-1, _HOLE_BYTES).any(axis=1)
    if used.all():
        return _write_bytes(f, chunk)
    # Each pair of transitions brackets one gap. Include a short all-zero
    # tail only when it extends a full gap.
    edges = np.flatnonzero(np.diff(used, prepend=True, append=True))
    cursor = 0
    for a, b in edges.reshape(-1, 2):
        start, end = int(a) * _HOLE_BYTES, int(b) * _HOLE_BYTES
        if end == stop and not data[stop:].any():
            end = len(data)
        _write_bytes(f, chunk[cursor:start])
        f.seek(end - start, os.SEEK_CUR)
        cursor = end
    _write_bytes(f, chunk[cursor:])


def _write_payload(f, rec, entry, sparse_file=False):
    digest = hashlib.blake2b(digest_size=16)
    start = f.tell()
    for part in _parts(rec):
        data = memoryview(part).cast("B")
        for offset in range(0, len(data), _CHUNK_BYTES):
            chunk = data[offset:offset + _CHUNK_BYTES]
            digest.update(chunk)
            if sparse_file and len(chunk) >= _HOLE_BYTES:
                _write_sparse(f, chunk)
            else:
                _write_bytes(f, chunk)
    if f.tell() - start != entry["bytes"]:
        raise VersionError("version changed size during save")
    entry["digest"] = digest.hexdigest()


def _write_archive(f, store, include_pairs, sparse_file=False, legacy=False):
    layout = [[key, n, str(p.dtype).replace("torch.", "")] for key, p, _, n in store._layout]
    head = {"format": FORMAT, "n": store.n, "layout": layout, "base_check": list(store.base_check)}
    head["versions"] = [_metadata(rec, name=name, ladder=rec["ladder"], check=list(rec["check"]))
                        for name, rec in store.versions.items()]
    if not legacy:
        head["base_manifest"] = _base_manifest(store)
        for rec, entry in zip(store.versions.values(), head["versions"]):
            if rec["missing"]:
                entry["missing"] = rec["missing"]
    if include_pairs:
        head["pairs"] = [_metadata(rec, path=list(rec["path"]), exclusive=rec["exclusive"],
                                   ladder=rec["ladder"]) for rec in store._pairs.values()]

    # Digests have fixed-width hex encodings. Leave room for them so the
    # payloads need only one pass, including any transfers from the GPU.
    length = len(json.dumps(head, separators=(",", ":")).encode())
    prefix = MAGIC + struct.pack("<I", length)
    f.seek(len(prefix) + length + 8)
    for rec, entry in zip(store.versions.values(), head["versions"]):
        _write_payload(f, rec, entry, sparse_file)
    if include_pairs:
        for rec, entry in zip(store._pairs.values(), head["pairs"]):
            _write_payload(f, rec, entry, sparse_file)
    end = f.tell()
    header = json.dumps(head, separators=(",", ":")).encode()
    if len(header) != length:
        raise VersionError("version metadata changed size during save")
    f.seek(0)
    for part in (prefix, header, hashlib.blake2b(header, digest_size=8).digest()):
        if f.write(part) != len(part):
            raise OSError("short write in version header")
    if sparse_file:
        # A final seek alone does not extend the file through a trailing gap.
        f.truncate(end)


def save_versions(store, path, *, include_pairs=False, sparse_file=False, legacy=False):
    """Atomically save an archive, optionally leaving long zero ranges unallocated."""
    if store.current is not None:
        raise VersionError("switch back to the base (use(None)) before saving")
    if type(include_pairs) is not bool:
        raise VersionError("include_pairs must be a boolean")
    if type(sparse_file) is not bool:
        raise VersionError("sparse_file must be a boolean")
    if type(legacy) is not bool:
        raise VersionError("legacy must be a boolean")
    path = os.path.abspath(os.fsdecode(path))
    try:
        mode = os.lstat(path).st_mode
    except FileNotFoundError:
        mode = None
    temp = tempfile.NamedTemporaryFile(dir=os.path.dirname(path), prefix=".mlcv-",
                                       suffix=".tmp", delete=False)
    try:
        with temp as f:
            _write_archive(f, store, include_pairs, sparse_file, legacy)
            f.flush()
            if mode is not None and stat.S_ISREG(mode):
                os.chmod(f.name, mode & 0o777)
            os.fsync(f.fileno())
        os.replace(temp.name, path)
    except BaseException:
        try:
            os.unlink(temp.name)
        except FileNotFoundError:
            pass
        raise
