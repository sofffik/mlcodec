"""safetensors files <-> mlcodec files (.fdlt), optionally against a base model's safetensors file.

    compress_file("model.safetensors", "model.fdlt")                             # single file
    compress_file("finetune.safetensors", "finetune.fdlt", base="base.safetensors")
    decompress_file("finetune.fdlt", "finetune.safetensors", base="base.safetensors")   # byte-identical to the original file
    tensors = load_file("finetune.fdlt", base="base.safetensors")                 # dict of tensors, like safetensors' load_file

Files are memory-mapped and handled tensor by tensor, so memory use stays near the size of the largest tensor.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md)."""
import contextlib, os, json, shutil, struct, hashlib, tempfile
import numpy as np

MAGIC = b"FDLT0001"
_DT = {"F32": ("float32", 4), "F16": ("float16", 2), "BF16": ("bfloat16", 2)}
_NP = {"F64": "float64", "F32": "float32", "F16": "float16", "BF16": "int16", "I64": "int64", "I32": "int32", "I16": "int16", "I8": "int8", "U8": "uint8", "BOOL": "bool", "U16": "uint16", "U32": "uint32", "U64": "uint64"}

def _open_st(path):
    mm = np.memmap(path, np.uint8, "r"); n = int(mm[:8].view("<u8")[0])
    if 8 + n > mm.size: raise ValueError("%s is not a safetensors file" % path)
    hb = bytes(mm[8:8 + n]); h = json.loads(hb); return mm, hb, h, 8 + n
def _tensors(h): return sorted(((k, v) for k, v in h.items() if k != "__metadata__"), key=lambda kv: kv[1]["data_offsets"][0])

@contextlib.contextmanager
def _replace_when_done(dst):
    """Opens a new file beside dst and moves it to dst only after everything was written. After an error (a wrong base, a
    damaged file, a full disk) a file that was already at dst is still there, unchanged. Needs room for both files."""
    dst = os.path.realpath(dst)
    if os.path.exists(dst) and not os.path.isfile(dst):          # a device or a pipe such as /dev/null: write into it
        with open(dst, "wb") as f: yield f
        return
    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(dst) + ".", suffix=".part", dir=os.path.dirname(dst))
    try:
        with os.fdopen(fd, "wb") as f: yield f
        if os.path.exists(dst): shutil.copymode(dst, tmp)
        elif os.name == "posix":                                # mkstemp makes the file private; give it the usual mode
            mask = os.umask(0); os.umask(mask); os.chmod(tmp, 0o666 & ~mask)
        os.replace(tmp, dst)
    except BaseException:
        try: os.unlink(tmp)
        except OSError: pass
        raise

def compress_file(src, dst, base=None, threads=None, level=0):
    """returns (compressed bytes, original bytes)"""
    from . import _encode_stream, _blob_digest, THREADS, trim
    threads = threads or THREADS; mm, hb, h, d0 = _open_st(src); bmm = bh = bd0 = None
    if base is not None: bmm, _, bh, bd0 = _open_st(base)
    meta = {"header_len": len(hb), "size": int(mm.size), "tensors": [], "base": base is not None}; pos = d0; plan = []
    for name, v in _tensors(h):
        a, e = v["data_offsets"]; a += d0; e += d0
        if a != pos: raise ValueError("unexpected gap in the safetensors data area")          # the format has no holes
        t = {"name": name, "len_raw": e - a}; job = None
        if v["dtype"] in _DT and e > a:
            dt, wb = _DT[v["dtype"]]; vt = "<u2" if wb == 2 else "<u4"; arr = np.frombuffer(mm, np.uint8, e - a, a).view(vt); ref = None
            if bh is not None and name in bh and bh[name]["dtype"] == v["dtype"] and bh[name]["shape"] == v["shape"]:
                ba, be = bh[name]["data_offsets"]; ref = np.ascontiguousarray(np.frombuffer(bmm, np.uint8, be - ba, ba + bd0).view(vt))
            elif bh is not None and name in bh and bh[name]["dtype"] in _DT and bh[name]["shape"] == v["shape"]:      # the base holds this tensor in another float type
                from . import _cast_bits
                bdt, bwb = _DT[bh[name]["dtype"]]; ba, be = bh[name]["data_offsets"]
                ref = np.ascontiguousarray(_cast_bits(np.ascontiguousarray(np.frombuffer(bmm, np.uint8, be - ba, ba + bd0).view("<u2" if bwb == 2 else "<u4")), bdt, dt)); t["ref_cast"] = bh[name]["dtype"]
            job = (np.ascontiguousarray(arr), wb * 8, ref)
        plan.append((t, a, e, job)); pos = e
    if pos != mm.size: raise ValueError("unexpected bytes after the last tensor")
    payloads = _encode_stream((job for _, _, _, job in plan if job is not None), threads, level)
    try:
        with _replace_when_done(dst) as f:
            f.write(MAGIC); f.write(hb)
            for t, a, e, job in plan:
                t["off"] = f.tell()
                if job is not None:                             # integrity: a checksum per block inside the stream
                    p = next(payloads); f.write(p); t.update(kind="fdl4", w=job[1], len=len(p), ref=job[2] is not None)
                else:
                    raw = memoryview(mm[a:e])
                    f.write(raw); t.update(kind="raw", len=e - a, ref=False, digest=_blob_digest(raw))
                meta["tensors"].append(t)
            foot = json.dumps(meta).encode(); f.write(foot); f.write(struct.pack("<Q", len(foot))); size = f.tell()
    finally: trim()
    return size, int(mm.size)

def _read_meta(path):
    f = open(path, "rb")
    try:
        if f.read(8) != MAGIC: raise ValueError("%s is not an mlcodec .fdlt file" % path)
        f.seek(0, 2); size = f.tell()
        if size < 16: raise ValueError("%s is too short to be an mlcodec .fdlt file" % path)
        f.seek(-8, 2); n = struct.unpack("<Q", f.read(8))[0]
        if n > size - 16 or n < 1: raise ValueError("%s has an invalid footer length %d (file size %d)" % (path, n, size))
        f.seek(size - 8 - n); foot = f.read(n)
        if len(foot) != n: raise ValueError("truncated footer of %s" % path)
        meta = json.loads(foot); f.seek(8); hb = f.read(meta["header_len"])
        if len(hb) != meta["header_len"]: raise ValueError("truncated header of %s" % path)
        footer_start = size - 8 - n
        end = 8 + meta["header_len"]
        for t in meta["tensors"]:
            off, ln = int(t["off"]), int(t["len"])
            if off < end or off + ln > footer_start:
                raise ValueError("%s has an inconsistent tensor layout (entry %s)" % (path, t["name"]))
            end = off + ln
        return f, meta, hb
    except Exception:
        f.close()
        raise

def _decode_tensors(path, base, threads):
    """yields (name, header entry, raw bytes as numpy uint8, header bytes) in file order"""
    from . import _decode_stream, _check_blob, _check_payload_digest, THREADS, trim
    threads = threads or THREADS; f, meta, hb = _read_meta(path); h = json.loads(hb); bmm = bh = bd0 = None
    if meta["base"]:
        if base is None: f.close(); raise ValueError("this file was compressed against a base model; pass base=")
        bmm, _, bh, bd0 = _open_st(base)
    def jobs():
        for t in meta["tensors"]:
            if t["kind"] != "fdl4": continue
            f.seek(t["off"]); buf = np.empty(t["len"], np.uint8); out = np.empty(t["len_raw"], np.uint8)
            if f.readinto(memoryview(buf)) != t["len"]:
                raise ValueError("truncated coded payload for %s in %s" % (t["name"], path))
            _check_payload_digest(buf, t, path)                 # only files written by 0.2.1-0.2.6 carry one
            ref = None
            if t["ref"]:
                if t["name"] not in bh: raise ValueError("the base model has no tensor %s" % t["name"])
                ba, be = bh[t["name"]]["data_offsets"]; ref = np.ascontiguousarray(np.frombuffer(bmm, np.uint8, be - ba, ba + bd0))
                if t.get("ref_cast"):                          # the base holds this tensor in another float type
                    from . import _cast_bits
                    if bh[t["name"]]["dtype"] != t["ref_cast"] or t["ref_cast"] not in _DT or h[t["name"]]["dtype"] not in _DT or ref.nbytes % _DT[t["ref_cast"]][1]:
                        raise ValueError("the base model holds tensor %s in another type than this file was compressed against" % t["name"])
                    ref = np.ascontiguousarray(_cast_bits(ref.view("<u2" if _DT[t["ref_cast"]][1] == 2 else "<u4"), _DT[t["ref_cast"]][0], _DT[h[t["name"]]["dtype"]][0])).view(np.uint8)
            hv = h[t["name"]]
            _check_blob(buf, _DT[hv["dtype"]][0], hv["shape"])
            if ref is not None and ref.nbytes != out.nbytes:
                raise ValueError("base tensor %s has a different byte size" % t["name"])
            yield buf, out.view(np.uint16 if t["w"] == 16 else np.uint32), ref
    decoded = _decode_stream(jobs(), threads)
    try:
        for t in meta["tensors"]:
            if t["kind"] == "fdl4": out = next(decoded).view(np.uint8)
            else:
                out = np.empty(t["len_raw"], np.uint8)
                if t["len_raw"]:
                    f.seek(t["off"])
                    if f.readinto(memoryview(out)) != t["len_raw"]:
                        raise ValueError("truncated raw payload for %s in %s" % (t["name"], path))
                    _check_payload_digest(out, t, path)
            yield t["name"], h[t["name"]], out, hb
    finally:
        f.close(); trim()

def decompress_file(src, dst, base=None, threads=None):
    """writes the original safetensors file back, byte for byte; returns its size"""
    first = True
    with _replace_when_done(dst) as g:
        for name, v, raw, hb in _decode_tensors(src, base, threads):
            if first: g.write(struct.pack("<Q", len(hb))); g.write(hb); first = False
            g.write(memoryview(raw))
        if first:                                               # a file with no tensors
            f, meta, hb = _read_meta(src); f.close(); g.write(struct.pack("<Q", len(hb))); g.write(hb)
        return g.tell()

def load_file(src, base=None, threads=None):
    """dict name -> torch tensor (numpy arrays if torch is not installed), like safetensors' load_file"""
    from . import _from_numpy
    out = {}
    for name, v, raw, _ in _decode_tensors(src, base, threads):
        a = raw.view(_NP[v["dtype"]]).reshape(v["shape"])
        if v["dtype"] == "BF16": out[name] = _from_numpy(a, "bfloat16")
        else:
            try:
                import torch
                out[name] = torch.from_numpy(a)
            except ImportError: out[name] = a
    return out

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()
