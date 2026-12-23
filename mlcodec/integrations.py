"""Convenience adapters for PyTorch / safetensors / Lightning-style checkpoints.

    from mlcodec.integrations import save_pretrained, load_pretrained
    save_pretrained(model, "model.fdls", base=base_state_dict)
    load_pretrained(model, "model.fdls", base=base_state_dict)

No heavy dependency is imported when this module is imported: torch, safetensors and
pytorch_lightning are imported lazily, inside the functions that need them. At import
time only the standard library and mlcodec itself are used.

Scope: these are *adapters*, not native framework integrations. In particular
``compress_checkpoint_dir`` / ``decompress_checkpoint_dir`` are a **generic
sharded-directory adapter**: they walk any directory of files (for example the
shards written by DeepSpeed or FSDP), compress the files that look like
safetensors and copy the rest. They do not understand DeepSpeed/FSDP metadata,
optimizer partitioning, resharding, or `Trainer.save_checkpoint` hooks; there is
no claim of full DeepSpeed, FSDP or PyTorch Lightning native integration.

Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md).
"""
import fnmatch
import hashlib
import json
import os
import shutil
import struct
import tempfile
from collections.abc import Mapping

if __package__:
    from . import st, torch_ckpt
else:  # allow running this file directly: python mlcodec/integrations.py
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import mlcodec

    st, torch_ckpt = mlcodec.st, mlcodec.torch_ckpt

_MANIFEST_FORMAT = "mlcodec-checkpoint-dir"
_MANIFEST_VERSION = 1


def _prev(value, allow_pickle=False):
    """A state-dict mapping stays as is; a path is read as an mlcodec checkpoint."""
    if value is None or isinstance(value, Mapping):
        return value
    if isinstance(value, (str, bytes, os.PathLike)):
        return torch_ckpt.torch_load(os.fspath(value), allow_pickle=allow_pickle)
    raise TypeError("base/prev must be a state-dict mapping, a checkpoint path, or None")


def _as_torch_tree(obj, map_location=None):
    """Turn numeric numpy leaves from ``torch_load`` back into torch tensors.

    ``mlcodec.torch_load`` decodes ordinary float/int tensors as numpy arrays
    (only bfloat16 becomes a torch tensor unless ``map_location`` was used). A
    state dict needs torch tensors, so convert the leaves lazily. A non-CPU
    ``map_location`` also moves already-converted torch tensors there. Values
    that cannot be converted are left alone. Torch is imported only when this
    helper is called.
    """
    import numpy as np
    import torch
    import mlcodec

    device = None
    if map_location is not None and str(map_location) != "cpu":
        device = torch.device(map_location)

    def place(t):
        return t.to(device) if device is not None else t

    def convert(v):
        if isinstance(v, torch.Tensor):
            return place(v)
        if isinstance(v, mlcodec.Bf16Array):
            t = torch.from_numpy(mlcodec._contig(v).view(np.ndarray)).view(torch.bfloat16)
            return place(t)
        if isinstance(v, np.ndarray):
            try:
                return place(torch.from_numpy(v))
            except (TypeError, ValueError):
                return v
        if isinstance(v, dict):
            return {k: convert(x) for k, x in v.items()}
        if isinstance(v, list):
            return [convert(x) for x in v]
        if isinstance(v, tuple):
            return tuple(convert(x) for x in v)
        return v

    return convert(obj)


def save_pretrained(model, path, base=None, threads=None, level=0, allow_pickle=False):
    """Save ``model.state_dict()`` as an mlcodec checkpoint.

    All tensor leaves are coded; ``base`` is an optional state-dict mapping (or a
    path to an earlier mlcodec checkpoint) used as a delta reference. Matching
    names, dtypes and shapes are coded against ``base``; the rest are coded on
    their own. Returns ``(file_bytes, raw_tensor_bytes)``.

    Limitations: torch is required (lazily imported by the codec when a tensor
    is seen), tensors are stored as CPU tensors without device/gradient flags,
    and model configuration is not saved -- only the state dict. Metadata must
    be JSON-serializable unless ``allow_pickle=True`` is used for a trusted file.
    """
    return torch_ckpt.torch_save(os.fspath(path), model.state_dict(),
                                 prev=_prev(base, allow_pickle), threads=threads,
                                 level=level, allow_pickle=allow_pickle)


def load_pretrained(model, path, base=None, map_location="cpu", strict=True,
                    allow_pickle=False):
    """Restore a checkpoint written by :func:`save_pretrained` into ``model``.

    ``base`` must be the same reference used at save time for a delta file.
    ``strict`` is forwarded to ``model.load_state_dict``. Returns ``model``.

    ``map_location`` controls the device of the decoded temporary state dict;
    ``model.load_state_dict`` still copies into the parameters wherever they
    already live. The default ``'cpu'`` returns torch tensors; ``None`` keeps
    the lower-level CPU result and is converted here.

    Limitations: an explicit ``map_location`` requires torch, and a non-CPU
    device must be available in the current process. The model itself is not
    moved; pass an already-placed model or call ``model.to(...)`` yourself.
    """
    state = _as_torch_tree(torch_ckpt.torch_load(os.fspath(path),
                                                 prev=_prev(base, allow_pickle),
                                                 allow_pickle=allow_pickle,
                                                 map_location=map_location), map_location)
    model.load_state_dict(state, strict=strict)
    return model


def _import_safetensors_save():
    try:
        from safetensors.torch import save_file
    except ImportError as e:
        raise ImportError("save_safetensors_model requires the 'safetensors' package "
                          "(pip install safetensors); mlcodec itself does not need it") from e
    return save_file


def save_safetensors_model(model, path, base=None, metadata=None):
    """Write ``model.state_dict()`` to a safetensors file and compress it.

    ``path`` is the destination ``.fdlt`` file. A temporary safetensors file is
    written next to it, compressed with :func:`mlcodec.st.compress_file`, then
    deleted. ``base`` is a *path* to a base safetensors file (not a state dict);
    ``metadata`` is passed to ``safetensors.torch.save_file``. Returns
    ``(output_path, compressed_bytes, original_safetensors_bytes)``.

    Limitations: requires both torch and safetensors, imported lazily. Safetensors
    requires plain contiguous CPU tensors, no shared storage and supported dtypes;
    the adapter calls ``detach().cpu().contiguous()`` but does not clone shared
    tensors, so unusual state dicts may need manual preparation. Metadata values
    must be strings. A safetensors file with an unusual layout (gaps between
    tensors) is rejected by the codec.
    """
    save_file = _import_safetensors_save()
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    dst = os.fspath(path)
    fd, tmp = tempfile.mkstemp(prefix=".mlcodec-st-", suffix=".safetensors",
                               dir=os.path.dirname(os.path.abspath(dst)))
    os.close(fd)
    try:
        save_file(state, tmp, **({"metadata": metadata} if metadata is not None else {}))
        size, raw = st.compress_file(tmp, dst, base=base)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return dst, size, raw


def _load_safetensors_file(path):
    """Prefer safetensors.torch.load_file; fall back to torch.load if needed."""
    try:
        from safetensors.torch import load_file
    except ImportError:
        try:
            import torch
        except ImportError as e:
            raise ImportError("load_safetensors_model needs either 'safetensors' or "
                              "'torch' to read the decompressed file") from e
        return torch.load(path, map_location="cpu", weights_only=True)   # never unpickle arbitrary objects from a model file
    return load_file(path)


def load_safetensors_model(model, path, base=None, output=None, strict=True):
    """Decompress a ``.fdlt`` file and load its state dict into ``model``.

    ``path`` is the compressed file written by :func:`save_safetensors_model`.
    The safetensors file is restored with :func:`mlcodec.st.decompress_file`
    (``base`` is a path to the base safetensors file, when one was used) and
    read with ``safetensors.torch.load_file``, falling back to ``torch.load``
    if safetensors is not installed. ``output`` optionally keeps the restored
    safetensors file; otherwise it is temporary and removed. Returns ``model``.

    Limitations: requires torch to load into a model. ``torch.load`` is only a
    best-effort fallback for environments without safetensors; it may not
    understand every safetensors file. ``strict`` is forwarded to
    ``model.load_state_dict``; optimizer state and model config are not included.
    """
    src = os.fspath(path)
    keep = output is not None
    if keep:
        out = os.fspath(output)
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    else:
        fd, out = tempfile.mkstemp(prefix=".mlcodec-st-", suffix=".safetensors",
                                   dir=os.path.dirname(os.path.abspath(src)))
        os.close(fd)
    try:
        st.decompress_file(src, out, base=base)
        state = _load_safetensors_file(out)
        model.load_state_dict(state, strict=strict)
    finally:
        if not keep and os.path.exists(out):
            os.remove(out)
    return model


def save_lightning_checkpoint(ckpt, path, prev=None, threads=None, level=0,
                              allow_pickle=False, fsync=False):
    """Save the dict returned by ``pytorch_lightning.Trainer.save_checkpoint``.

    ``ckpt`` is a mapping with keys such as ``state_dict``, ``optimizer_states``,
    ``lr_schedulers``, ``callbacks``, ``epoch`` and ``global_step``. It is passed
    to :func:`mlcodec.torch_save` unchanged: tensor leaves (model weights,
    optimizer moments, scheduler tensors) are coded, and other values are JSON
    by default or pickled when ``allow_pickle=True``. ``prev`` is an optional
    earlier checkpoint dict (or path) for delta coding. Returns
    ``(file_bytes, raw_tensor_bytes)``.

    Limitations: this is a plain dict adapter, not a Lightning hook -- nothing
    imports pytorch_lightning and ``Trainer.save_checkpoint`` is not replaced.
    Lightning callbacks/schedulers often contain non-JSON objects; in that case
    pass ``allow_pickle=True`` and only load files you trust. Delta coding only
    helps when the reference tensors match by name, dtype and shape.
    """
    if not isinstance(ckpt, Mapping):
        raise TypeError("ckpt must be the dict returned by Trainer.save_checkpoint")
    return torch_ckpt.torch_save(os.fspath(path), ckpt, prev=_prev(prev, allow_pickle),
                                 threads=threads, level=level,
                                 allow_pickle=allow_pickle, fsync=fsync)


def load_lightning_checkpoint(path, prev=None, allow_pickle=False, map_location=None):
    """Load a checkpoint written by :func:`save_lightning_checkpoint`.

    Returns the original dict (``state_dict``, ``optimizer_states``, ...).
    ``prev`` is the reference checkpoint dict/path needed for a delta file.

    Limitations: no Lightning import and no automatic restore into a ``Trainer``;
    feed the dict into your usual Lightning restore path. Pickled metadata needs
    ``allow_pickle=True`` and a trusted file. Numeric numpy leaves are converted
    back to torch tensors, so the original numpy-vs-torch distinction is not
    preserved. ``map_location`` is forwarded to torch for tensor leaves; a
    non-CPU device requires torch and is available in the current process.
    """
    return _as_torch_tree(torch_ckpt.torch_load(os.fspath(path),
                                                prev=_prev(prev, allow_pickle),
                                                allow_pickle=allow_pickle,
                                                map_location=map_location), map_location)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _looks_like_safetensors(path):
    """True for a ``.safetensors`` file with a readable JSON header."""
    if os.path.splitext(path)[1].lower() != ".safetensors":
        return False
    try:
        with open(path, "rb") as f:
            head = f.read(8)
            if len(head) != 8:
                return False
            n = struct.unpack("<Q", head)[0]
            return isinstance(json.loads(f.read(n)), dict)
    except (OSError, ValueError, struct.error):
        return False


def _manifest_path(rel):
    """Manifest paths always use '/' and may not escape their root."""
    rel = str(rel).replace("\\", "/")
    norm = os.path.normpath(rel)
    head = norm.replace("/", os.sep).split(os.sep)[0]
    if not rel or os.path.isabs(norm) or head == "..":
        raise ValueError("unsafe manifest path %r" % rel)
    return rel, norm


def compress_checkpoint_dir(src_dir, dst_dir, base_dir=None, pattern="*",
                            threads=None, level=0):
    """Compress a sharded checkpoint directory (generic, not DeepSpeed/FSDP-native).

    Every regular file under ``src_dir`` whose name or relative path matches
    ``pattern`` (``fnmatch`` syntax) is written to the same relative path under
    ``dst_dir``. Files that look like safetensors are compressed with
    :func:`mlcodec.st.compress_file`; all other files are copied byte for byte.
    If ``base_dir`` is given, a file at the *same relative path* is used as the
    safetensors reference for delta coding. A ``manifest.json`` describing each
    file (kind, sizes, SHA-256, base path) is written to ``dst_dir`` and returned.

    Limitations: this walks files only -- it does not parse DeepSpeed/FSDP/
    Lightning metadata, renumber shards, split or merge them, or understand
    optimizer partitioning. References are matched by identical relative path
    only. Compressed files keep their original names (including
    ``.safetensors``); the manifest ``kind`` field says whether a file is coded.
    Raw copies preserve contents but not permissions or timestamps.
    """
    src = os.fspath(src_dir)
    dst = os.fspath(dst_dir)
    if not os.path.isdir(src):
        raise ValueError("src_dir is not a directory: %s" % src)
    base = os.fspath(base_dir) if base_dir is not None else None
    os.makedirs(dst, exist_ok=True)
    files = []
    for root, dirs, names in os.walk(src):
        dirs.sort()
        for name in sorted(names):
            src_file = os.path.join(root, name)
            if not os.path.isfile(src_file):
                continue
            rel = os.path.relpath(src_file, src)
            rel_posix, _ = _manifest_path(rel)
            if not (fnmatch.fnmatch(name, pattern) or fnmatch.fnmatch(rel_posix, pattern)):
                continue
            dst_file = os.path.join(dst, rel)
            os.makedirs(os.path.dirname(dst_file), exist_ok=True)
            entry = {"path": rel_posix, "sha256": _sha256(src_file), "base": None}
            if _looks_like_safetensors(src_file):
                ref = None
                if base is not None:
                    candidate = os.path.join(base, rel)
                    if os.path.isfile(candidate) and _looks_like_safetensors(candidate):
                        ref, entry["base"] = candidate, rel_posix
                size, raw = st.compress_file(src_file, dst_file, base=ref,
                                             threads=threads, level=level)
                entry.update(kind="mlcodec", size=size, raw_size=raw)
            else:
                shutil.copyfile(src_file, dst_file)
                entry.update(kind="raw", size=os.path.getsize(dst_file),
                             raw_size=os.path.getsize(src_file))
            files.append(entry)
    manifest = {"format": _MANIFEST_FORMAT, "version": _MANIFEST_VERSION,
                "pattern": pattern, "files": files}
    with open(os.path.join(dst, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    return manifest


def decompress_checkpoint_dir(src_dir, dst_dir, base_dir=None):
    """Restore a directory written by :func:`compress_checkpoint_dir`.

    ``src_dir`` must contain ``manifest.json``. Each file's stored size is
    checked before and after restoration, coded files are decoded with
    :func:`mlcodec.st.decompress_file` (using ``base_dir`` when a reference was
    recorded), raw files are copied back, and SHA-256 is verified. Returns
    ``dst_dir``.

    Limitations: generic byte-level restore only -- no framework metadata is
    interpreted and files not listed in the manifest are ignored. A coded file
    that used a base cannot be restored without ``base_dir``.
    """
    src = os.fspath(src_dir)
    dst = os.fspath(dst_dir)
    with open(os.path.join(src, "manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)
    if (manifest.get("format") != _MANIFEST_FORMAT
            or manifest.get("version") != _MANIFEST_VERSION
            or not isinstance(manifest.get("files"), list)):
        raise ValueError("not an mlcodec checkpoint directory: %s" % src)
    base = os.fspath(base_dir) if base_dir is not None else None
    os.makedirs(dst, exist_ok=True)
    for entry in manifest["files"]:
        rel_posix, rel = _manifest_path(entry["path"])
        src_file = os.path.join(src, rel)
        dst_file = os.path.join(dst, rel)
        if not os.path.isfile(src_file):
            raise FileNotFoundError(src_file)
        if os.path.getsize(src_file) != entry["size"]:
            raise ValueError("size mismatch for %s: manifest says %s, found %s"
                             % (rel_posix, entry["size"], os.path.getsize(src_file)))
        ref = None
        if entry.get("base"):
            if base is None:
                raise ValueError("%s was coded against a base; pass base_dir=" % rel_posix)
            _, base_rel = _manifest_path(entry["base"])
            ref = os.path.join(base, base_rel)
            if not os.path.isfile(ref):
                raise FileNotFoundError(ref)
        elif base is not None:
            candidate = os.path.join(base, rel)
            if os.path.isfile(candidate):
                ref = candidate                        # ignored by the codec if unused
        os.makedirs(os.path.dirname(dst_file), exist_ok=True)
        kind = entry.get("kind")
        if kind == "mlcodec":
            written = st.decompress_file(src_file, dst_file, base=ref)
        elif kind == "raw":
            shutil.copyfile(src_file, dst_file)
            written = os.path.getsize(dst_file)
        else:
            raise ValueError("unknown manifest kind %r for %s" % (kind, rel_posix))
        if written != entry["raw_size"] or os.path.getsize(dst_file) != entry["raw_size"]:
            raise ValueError("restored size mismatch for %s: expected %s, got %s"
                             % (rel_posix, entry["raw_size"], written))
        if entry.get("sha256") and _sha256(dst_file) != entry["sha256"]:
            raise ValueError("checksum mismatch for %s" % rel_posix)
    return dst


def _safetensors_bytes(arrays):
    """Build a tiny valid safetensors file in memory (no safetensors package)."""
    import numpy as np
    header = {}
    offset = 0
    for name, a in arrays.items():
        a = np.ascontiguousarray(a)
        dt = {np.dtype("float32"): "F32", np.dtype("float16"): "F16"}[a.dtype]
        header[name] = {"dtype": dt, "shape": list(a.shape),
                        "data_offsets": [offset, offset + a.nbytes]}
        offset += a.nbytes
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * ((-len(hb)) % 8)
    return struct.pack("<Q", len(hb)) + hb + b"".join(np.ascontiguousarray(a).tobytes()
                                                      for a in arrays.values())


if __name__ == "__main__":
    """Tiny self-test: generic directory adapter only, no torch needed."""
    import io
    import numpy as np

    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "src")
        base_dir = os.path.join(d, "base")
        dst = os.path.join(d, "dst")
        out = os.path.join(d, "out")
        base_out = os.path.join(d, "out-base")
        os.makedirs(os.path.join(src, "shards"))
        os.makedirs(base_dir)
        rng = np.random.default_rng(0)
        w = (rng.standard_normal(4096) * 0.01).astype(np.float32)
        b = (w * 1.0001).astype(np.float32)
        npy = io.BytesIO()
        np.save(npy, w)
        expected = {
            "config.json": b'{"layers": 2}',
            "shards/data.npy": npy.getvalue(),
        }
        with open(os.path.join(src, "config.json"), "wb") as f:
            f.write(expected["config.json"])
        np.save(os.path.join(src, "shards", "data.npy"), w)
        st_bytes = _safetensors_bytes({"w": b})
        with open(os.path.join(src, "shards", "weights.safetensors"), "wb") as f:
            f.write(st_bytes)
        os.makedirs(os.path.join(base_dir, "shards"))
        with open(os.path.join(base_dir, "shards", "weights.safetensors"), "wb") as f:
            f.write(_safetensors_bytes({"w": w}))

        manifest = compress_checkpoint_dir(src, dst, threads=1)
        assert os.path.isfile(os.path.join(dst, "manifest.json"))
        assert len(manifest["files"]) == 3
        assert decompress_checkpoint_dir(dst, out) == out
        for rel, data in expected.items():
            with open(os.path.join(out, rel), "rb") as f:
                assert f.read() == data, rel
        with open(os.path.join(out, "shards", "weights.safetensors"), "rb") as f:
            assert f.read() == st_bytes

        delta = compress_checkpoint_dir(src, os.path.join(d, "dst-delta"),
                                        base_dir=base_dir, threads=1)
        assert any(e["base"] for e in delta["files"]), delta
        assert len(decompress_checkpoint_dir(os.path.join(d, "dst-delta"),
                                             base_out, base_dir=base_dir)) > 0
        with open(os.path.join(base_out, "shards", "weights.safetensors"), "rb") as f:
            assert f.read() == st_bytes

        sizes = sum(e["size"] for e in manifest["files"])
        print("integrations self-test passed: %d files, %d compressed bytes, delta round trip OK"
              % (len(manifest["files"]), sizes))
