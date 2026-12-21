"""Read immutable MLCVERS1 archives with optional file-backed arrays and Rust validation.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0.
Commercial use requires a separate written licence. See LICENSE.md.
"""
from contextlib import nullcontext
import ctypes
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import struct
import sys

import numpy as np

if __package__:
    from .mlcodec_versions import FORMAT, MAGIC, VersionError
    from .mlcodec_writer import _base_manifest
else:
    from mlcodec_versions import FORMAT, MAGIC, VersionError
    from mlcodec_writer import _base_manifest


def _validator(loader):
    if loader not in ("auto", "python", "rust"):
        raise VersionError("loader must be 'auto', 'python' or 'rust'")
    if loader == "python":
        return None
    configured = os.environ.get("MLCODEC_VERSIONS_RUST_LIB")
    if configured:
        path = Path(configured)
        if not path.is_absolute():
            raise VersionError("MLCODEC_VERSIONS_RUST_LIB must be an absolute library path")
    else:
        suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
        path = Path(__file__).resolve().with_name("_mlcv_loader" + suffix)
        if loader == "auto" and not path.is_file():
            return None

    # Load only a designated sidecar, never a path derived from archive data.
    try:
        native = ctypes.CDLL(str(path))
        if native.mlcv_loader_abi() != 1:
            raise VersionError("incompatible Rust loader ABI")
        validate = native.mlcv_validate_level
    except (OSError, AttributeError) as exc:
        raise VersionError(f"could not load the optional Rust reader at {path}") from exc

    size = ctypes.c_size_t
    flags = ("C_CONTIGUOUS", "ALIGNED")
    validate.argtypes = [np.ctypeslib.ndpointer(np.uint8, ndim=1, flags=flags), size,
                         np.ctypeslib.ndpointer(np.int32, ndim=1, flags=flags), size, size, size]
    validate.restype = ctypes.c_int64

    def count(codes, offsets, n, width):
        result = validate(codes, codes.size, offsets, offsets.size, n, width)
        if result < 0:
            raise VersionError("block offsets or escape count do not match the codes")
        return result
    return count


def _header(buf):
    if buf[:8] != MAGIC:
        raise VersionError("not an mlcodec versions file")
    length = struct.unpack_from("<I", buf, 8)[0]
    if length + 20 > len(buf):
        raise VersionError("header length out of range")
    raw = buf[12:12 + length]
    if hashlib.blake2b(raw, digest_size=8).digest() != buf[12 + length:20 + length]:
        raise VersionError("header checksum mismatch")
    try:
        head = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise VersionError("header is not valid JSON") from exc
    if (not isinstance(head, dict) or head.get("format") != FORMAT
            or not isinstance(head.get("versions"), list)):
        raise VersionError("unsupported versions format")
    return head, 20 + length


def _natural(x):
    return type(x) is int and x >= 0


def _valid_name(name):
    return isinstance(name, (str, int)) or (isinstance(name, float) and math.isfinite(name))


def _payload_size(v, store, *, pair=False):
    """Check counts and tensor byte ranges before constructing any views."""
    if not isinstance(v, dict):
        raise VersionError("invalid version record")
    levels, ladder, check = v.get("levels"), v.get("ladder"), v.get("check")
    if (not isinstance(ladder, list) or not 1 <= len(ladder) <= 4
            or not all(_natural(w) for w in ladder)
            or not isinstance(levels, list) or len(levels) != len(ladder)
            or (not pair and (not isinstance(check, list) or len(check) != 2 or not all(map(_natural, check))))
            or not _natural(v.get("top")) or not _natural(v.get("bytes"))
            or not isinstance(v.get("other"), list)):
        raise VersionError("invalid version metadata")
    size = 2 * v["top"]
    for level in levels:
        if not isinstance(level, list) or len(level) != 4 or not all(map(_natural, level)):
            raise VersionError("invalid level sizes")
        size += level[2] + 4 * level[3]
    seen = set()
    for item in v["other"]:
        if not isinstance(item, list) or len(item) != 4:
            raise VersionError("invalid extra tensor metadata")
        key, dtype, shape, nb = item
        if not isinstance(key, str) or key not in store._other or key in seen:
            raise VersionError("unknown or duplicate extra tensor")
        seen.add(key)
        tensor = store._other[key]
        if (dtype != str(tensor.dtype).replace("torch.", "") or shape != list(tensor.shape)
                or not all(map(_natural, shape)) or not _natural(nb)
                or nb != tensor.numel() * tensor.element_size()):
            raise VersionError(f"extra tensor {key!r} has the wrong shape, type or byte count")
        size += nb
    if size != v["bytes"]:
        raise VersionError("payload size mismatch")
    return size


def _read_payloads(store, head, view, pos, validate, mapped, selected, verify, sparse):
    seen, pairs = set(), set()
    parameters = {name for name, _, _, _ in store._layout}
    if not isinstance(head.get("pairs", []), list):
        raise VersionError("invalid pair directory")
    for is_pair, records in ((False, head["versions"]), (True, head.get("pairs", []))):
        for v in records:
            end = pos + _payload_size(v, store, pair=is_pair)
            if end > len(view):
                raise VersionError("version payload runs past the end of the file")
            if is_pair:
                path = v.get("path")
                if (not isinstance(path, list) or len(path) != 2 or path[0] == path[1]
                        or not all(_valid_name(k) and k in seen for k in path)
                        or type(v.get("exclusive")) is not bool or v["other"]):
                    raise VersionError("invalid pair metadata or unknown endpoints")
                key = frozenset(path)
                if key in pairs:
                    raise VersionError("duplicate pair")
                pairs.add(key)
                wanted = selected is None or key <= selected
            else:
                key = v.get("name")
                if not _valid_name(key) or key in seen:
                    raise VersionError("reserved or duplicate version name")
                missing = v.get("missing", [])
                if (not isinstance(missing, list)
                        or not all(isinstance(k, str) and k in parameters for k in missing)
                        or len(set(missing)) != len(missing)):
                    raise VersionError("invalid missing parameter names")
                seen.add(key)
                wanted = selected is None or key in selected
            if wanted:
                with view[pos:end] as payload:
                    if hashlib.blake2b(payload, digest_size=16).hexdigest() != v.get("digest"):
                        raise VersionError(f"version or pair {key!r}: data checksum mismatch")
                    rec = store._parse(v, payload, validate_level=validate, mapped=mapped, pair=is_pair)
                if is_pair:
                    store._restore_pair(rec, verify, sparse)
                    store._pairs[key] = rec
                else:
                    store.versions[key] = rec
            pos = end
    if pos != len(view):
        raise VersionError("trailing bytes after the last version")
    if selected is not None and selected - seen:
        raise VersionError(f"unknown version names: {selected - seen!r}")


def load_versions(cls, model, path, verify=True, *, loader="auto", mapped=False, names=None,
                  sparse="auto", strict_base=False, **store_kwargs):
    """Read selected records. In mapped mode the file must stay immutable for the store's lifetime."""
    if type(mapped) is not bool:
        raise VersionError("mapped must be a boolean")
    if type(strict_base) is not bool:
        raise VersionError("strict_base must be a boolean")
    if isinstance(names, (str, bytes)):
        raise VersionError("names must be a collection of version names")
    try:
        selected = None if names is None else frozenset(names)
    except TypeError as exc:
        raise VersionError("names must be a collection of version names") from exc
    if selected is not None and not all(map(_valid_name, selected)):
        raise VersionError("invalid version name")
    validate = _validator(loader)
    with open(path, "rb") as src:
        if os.fstat(src.fileno()).st_size < 20:
            raise VersionError("not an mlcodec versions file")
        # ACCESS_COPY makes NumPy views usable by torch.from_numpy without
        # letting tensor writes change the source. The last live view owns
        # the mapping. Default loads still close their map immediately.
        buf = mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_COPY if mapped else mmap.ACCESS_READ)
        with nullcontext(buf) if mapped else buf:
            head, pos = _header(buf)
            if strict_base and "base_manifest" not in head:
                raise VersionError("strict_base requires an archive with a base manifest")
            store = cls(model, **store_kwargs)
            store.loader_backend = "rust" if validate is not None else "python"
            store.mapped = mapped
            layout = [[key, n, str(p.dtype).replace("torch.", "")] for key, p, _, n in store._layout]
            if head.get("layout") != layout or head.get("n") != store.n:
                raise VersionError("the model's parameters differ from the saved base (names, sizes or types)")
            if head.get("base_check") != list(store.base_check):
                raise VersionError("the model holds a DIFFERENT base than the one these versions were made against")
            if "base_manifest" in head:
                manifest = head["base_manifest"]
                # An equal JSON value can still have the wrong type (e.g. true == 1).
                if (manifest != _base_manifest(store)
                        or not all(_natural(d) for shape in manifest["shapes"].values() for d in shape)):
                    raise VersionError("base manifest mismatch (parameter shapes, ties or extra weights)")
            with memoryview(buf) as view:
                _read_payloads(store, head, view, pos, validate, mapped, selected, verify, sparse)
    if verify:
        for name in store.versions:
            store.use(name, verify=True)
            store.use(None, verify=True)
    return store
