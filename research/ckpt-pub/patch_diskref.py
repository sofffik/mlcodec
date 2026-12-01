"""Reference of the next save kept on local disk (memory-mapped raw file) instead of a copy in memory."""
p = "C:/tmp/mlcodec-pkg/mlcodec/torch_ckpt.py"; s = open(p, encoding="utf-8").read()

old = "import struct\n\nimport numpy as np\n"
new = "import struct\nimport tempfile\nimport weakref\n\nimport numpy as np\n"
assert s.count(old) == 1; s = s.replace(old, new)

old = '''class TorchCheckpointWriter:
    """Keeps the last checkpoint in memory; each save is coded against it.

    Memory: one copy of the checkpoint is held between saves (the reference for the next save). The old reference is
    released before the new copy is taken, so a save does not hold two copies at once. If taking the copy fails, the
    next save is a full one."""

    def __init__(self, threads=None, level=0, allow_pickle=False):
        self.prev = None
        self.threads = threads
        self.level = level
        self.allow_pickle = allow_pickle

    def save(self, path, obj, fsync=False):
        r = torch_save(path, obj, prev=self.prev, threads=self.threads, level=self.level,
                       fsync=fsync, allow_pickle=self.allow_pickle)
        self.prev = None                         # release the old reference first: never two copies at once
        self.prev = _clone(obj)
        return r
'''
new = '''def _tensor_meta(v):
    """(dtype name, shape, byte count) of a tensor leaf without copying it"""
    if isinstance(v, Bf16Array):
        return "bfloat16", tuple(v.shape), int(v.size) * 2
    if isinstance(v, np.ndarray):
        return str(v.dtype), tuple(v.shape), int(v.nbytes)
    return str(v.dtype).replace("torch.", ""), tuple(v.shape), int(v.numel()) * int(v.element_size())


def _drop_ref_file(h):
    mm, h["mm"] = h.get("mm"), None
    if mm is not None:
        try:
            mm._mmap.close()
        except Exception:                        # views of the file are still alive somewhere: leave the mapping to them
            pass
        del mm
    path, h["path"] = h.get("path"), None
    if path:
        try:
            os.remove(path)
        except OSError:
            pass


class _DiskRef:
    """A checkpoint kept as a raw scratch file on local disk and memory-mapped, in place of a copy in memory.

    ``store(obj)`` writes every tensor of ``obj`` into the file, one tensor at a time, and returns an object of the
    same shape whose tensor leaves are views of the file (bfloat16 as ``Bf16Array``). When the next object has the
    same tensors (types, shapes, order) the file is rewritten in place, so the disk holds one raw checkpoint. The
    pages belong to the file cache: the system writes them out and takes them back when memory is short. The file is
    removed by ``close()``, when the object is collected, or at interpreter exit."""

    def __init__(self, directory):
        self.dir = os.fspath(directory)
        self.layout = None
        self.tree = None
        self._h = {"mm": None, "path": None}
        self._fin = weakref.finalize(self, _drop_ref_file, self._h)

    @property
    def path(self):
        return self._h["path"]

    def close(self):
        self.tree = None
        self.layout = None
        _drop_ref_file(self._h)

    def store(self, obj):
        metas = []

        def scan(v):
            if _is_tensor(v):
                metas.append(_tensor_meta(v))
            elif isinstance(v, dict):
                for x in v.values():
                    scan(x)
            elif isinstance(v, (list, tuple)):
                for x in v:
                    scan(x)

        scan(obj)
        offs, pos = [], 0
        for _, _, nb in metas:
            offs.append(pos)
            pos += (nb + 63) & ~63               # every tensor starts on a 64-byte boundary
        layout = (tuple(metas), pos)
        self.tree = None                         # the views of the old contents go first; a failure below leaves no reference
        if layout != self.layout or self._h["mm"] is None:
            self.close()
            os.makedirs(self.dir, exist_ok=True)
            fd, path = tempfile.mkstemp(prefix="mlcodec-ref-", suffix=".raw", dir=self.dir)
            os.close(fd)
            self._h["path"] = path
            self._h["mm"] = np.memmap(path, np.uint8, "w+", shape=(max(pos, 1),))
            self.layout = layout
        mm = self._h["mm"]
        it = iter(zip(metas, offs))

        def build(v):
            if _is_tensor(v):
                (dt, shape, nb), off = next(it)
                dst = mm[off:off + nb]
                if nb:
                    a, _ = _as_numpy(v)          # a tensor on a GPU is brought to the CPU here, one tensor at a time
                    dst[:] = a.reshape(-1).view(np.uint8)
                    del a
                leaf = dst.view(_np_dtype(dt)).reshape(shape)
                return leaf.view(Bf16Array) if dt == "bfloat16" else leaf
            if isinstance(v, dict):
                return {k: build(x) for k, x in v.items()}
            if isinstance(v, list):
                return [build(x) for x in v]
            if isinstance(v, tuple):
                return tuple(build(x) for x in v)
            try:
                return copy.deepcopy(v)
            except Exception:
                return v

        try:
            tree = build(obj)
        except BaseException:
            self.close()
            raise
        self.tree = tree
        return tree


class TorchCheckpointWriter:
    """Keeps the last checkpoint as the reference; each save is coded against it.

    Where the reference lives:

    - by default in memory: one copy of the checkpoint is held between saves. The old reference is released before
      the new copy is taken, so a save does not hold two copies at once;
    - with ``ref_dir=`` (a directory on a local disk) in a raw scratch file there, memory-mapped: nothing of the
      checkpoint's size stays in the process between saves; the disk holds one raw checkpoint. The file is removed
      by ``close()`` or when the writer is collected.

    If keeping the reference fails, the next save is a full one."""

    def __init__(self, threads=None, level=0, allow_pickle=False, ref_dir=None):
        self.prev = None
        self.threads = threads
        self.level = level
        self.allow_pickle = allow_pickle
        self._disk = _DiskRef(ref_dir) if ref_dir is not None else None

    def save(self, path, obj, fsync=False):
        r = torch_save(path, obj, prev=self.prev, threads=self.threads, level=self.level,
                       fsync=fsync, allow_pickle=self.allow_pickle)
        self.prev = None                         # release the old reference first: never two copies at once
        self.prev = self._disk.store(obj) if self._disk is not None else _clone(obj)
        return r

    def close(self):
        self.prev = None
        if self._disk is not None:
            self._disk.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
'''
assert s.count(old) == 1; s = s.replace(old, new)
if "_np_dtype" not in s.split("MAGIC = b")[0]:
    old = "_decode_stream, _encode_into, _encode_stream, _from_numpy, _read_exact, trim)"
    assert s.count(old) == 1; s = s.replace(old, "_decode_stream, _encode_into, _encode_stream, _from_numpy, _np_dtype, _read_exact, trim)")
open(p, "w", encoding="utf-8", newline="\n").write(s)

p = "C:/tmp/mlcodec-pkg/mlcodec/hooks.py"; s = open(p, encoding="utf-8").read()
old = '''    def __init__(self, path=None, path_fn=None, prev=None, threads=None, level=0,
                 fsync=False, allow_pickle=False, restore=False, map_location=None):
        if path is None and path_fn is None:
            raise ValueError("LightningMLCodecCallback needs path or path_fn")
'''
new = '''    def __init__(self, path=None, path_fn=None, prev=None, threads=None, level=0,
                 fsync=False, allow_pickle=False, restore=False, map_location=None, ref_dir=None):
        if path is None and path_fn is None:
            raise ValueError("LightningMLCodecCallback needs path or path_fn")
        # ref_dir: keep the reference(s) as raw scratch files in that local directory, memory-mapped, not in memory
        self._disk = [torch_ckpt._DiskRef(ref_dir), torch_ckpt._DiskRef(ref_dir)] if ref_dir is not None else None
'''
assert s.count(old) == 1; s = s.replace(old, new)
old = '''        self.last_prev = ref if self.restore else None
        self._ref_released = ref is not None and not self.restore
        self.prev = ref = None
        self.prev = torch_ckpt._clone(checkpoint)
        return self.last_result
'''
new = '''        self.last_prev = ref if self.restore else None
        self._ref_released = ref is not None and not self.restore
        self.prev = ref = None
        if self._disk is None:
            self.prev = torch_ckpt._clone(checkpoint)
        else:
            if self.restore:                     # the file that holds the reference of this save is kept; the other one is rewritten
                self._disk.reverse()
            self.prev = self._disk[0].store(checkpoint)
        return self.last_result

    def close(self):
        """Drop the references; with ref_dir, remove the scratch files."""
        self.prev = self.last_prev = None
        for d in self._disk or ():
            d.close()
'''
assert s.count(old) == 1; s = s.replace(old, new)
old = '''    compressed copy back into the dict Lightning supplies. Memory held between
    saves: one copy of the checkpoint, two with ``restore=True``.
'''
new = '''    compressed copy back into the dict Lightning supplies. Memory held between
    saves: one copy of the checkpoint, two with ``restore=True``. With
    ``ref_dir=`` (a directory on a local disk) the copies are raw scratch files
    there, memory-mapped, and nothing of the checkpoint's size stays in memory.
'''
assert s.count(old) == 1; s = s.replace(old, new)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("ok")
