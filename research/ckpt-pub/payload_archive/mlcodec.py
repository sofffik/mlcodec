"""mlcodec: lossless codec for machine-learning tensors (lab prototype, Python wrapper around the fdl4 C library).

    import mlcodec
    blob = mlcodec.compress(arr)                 # numpy float16 / float32 array (or a 16-bit view of bfloat16)
    blob = mlcodec.compress(arr, ref=old_arr)    # coded as a change against an earlier version of the same tensor
    arr2 = mlcodec.decompress(blob, arr.dtype, arr.shape, ref=old_arr)

    mlcodec.save_state("ckpt.fdls", state)               # state: dict name -> numpy array or torch tensor
    mlcodec.save_state("ckpt.fdls", state, prev=old)     # against a previous state (checkpoint, base model)
    state2 = mlcodec.load_state("ckpt.fdls", prev=old)

    w = mlcodec.CheckpointWriter()                       # keeps a copy of the last saved state in memory:
    w.save("step1000.fdls", state)                       # every later save is coded against it without reading or decoding any old file
    w.save("step2000.fdls", state)

Every load is bit-exact. Float tensors use the codec; everything else is stored raw."""
import os, sys, json, struct, ctypes, numpy as np
_here = os.path.dirname(os.path.abspath(__file__))
def _load():
    names = ["fdl4.dll"] if os.name == "nt" else ["libfdl4.so", "libfdl4.dylib"]
    for d in (os.environ.get("FDL4_LIB_DIR", ""), _here, os.getcwd()):
        for n in names:
            p = os.path.join(d, n)
            if d and os.path.exists(p): return ctypes.CDLL(p)
    raise OSError("fdl4 library not found; build it with: cc -O3 -pthread -shared -fPIC -o libfdl4.so fdl4.c")
_lib = _load()
_lib.fdl4_bound.restype = ctypes.c_size_t; _lib.fdl4_bound.argtypes = [ctypes.c_int, ctypes.c_size_t]
_lib.fdl4_encode.restype = ctypes.c_size_t; _lib.fdl4_encode.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
_lib.fdl4_decode.restype = ctypes.c_int; _lib.fdl4_decode.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
THREADS = os.cpu_count() or 1
_W = {"float32": 32, "float16": 16, "bfloat16": 16}

class Bf16Array(np.ndarray):
    """bfloat16 values held as a numpy int16 array (numpy has no bfloat16); make one with as_bf16(int16_array)"""
def as_bf16(a): return np.ascontiguousarray(a).view(np.int16).view(Bf16Array)
def _as_numpy(t):
    """numpy array or torch tensor -> (contiguous numpy array sharing memory where possible, dtype name)"""
    if isinstance(t, Bf16Array): return np.ascontiguousarray(t).view(np.ndarray), "bfloat16"
    if isinstance(t, np.ndarray): return np.ascontiguousarray(t), str(t.dtype)
    import torch                                           # only needed when torch tensors are passed
    t = t.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16: return t.view(torch.int16).numpy(), "bfloat16"
    return t.numpy(), str(t.dtype).replace("torch.", "")
def _from_numpy(a, dtype):
    if dtype == "bfloat16":
        try:
            import torch
            return torch.from_numpy(a).view(torch.bfloat16)
        except ImportError: return a.view(Bf16Array)
    return a
def _np_dtype(dtype): return np.dtype("int16") if dtype == "bfloat16" else np.dtype(dtype)

def _encode_into(a, w, ref, threads):
    n = a.size; cap = _lib.fdl4_bound(w, n); out = np.empty(cap, np.uint8)
    ln = _lib.fdl4_encode(w, a.ctypes.data, ref.ctypes.data if ref is not None else None, n, out.ctypes.data, cap, threads)
    if not ln: raise RuntimeError("fdl4_encode failed")
    return out, ln
def compress(a, ref=None, threads=None):
    a, dt = _as_numpy(a); w = _W[dt]
    if ref is not None:
        ref, rdt = _as_numpy(ref); assert rdt == dt and ref.shape == a.shape, "reference must have the same dtype and shape"
    out, ln = _encode_into(a, w, ref, threads or THREADS); return out[:ln].tobytes()
def decompress(blob, dtype, shape, ref=None, threads=None):
    dtype = str(dtype).replace("torch.", ""); w = _W[dtype]; a = np.empty(shape, _np_dtype(dtype)); buf = np.frombuffer(blob, np.uint8)
    if ref is not None: ref, _ = _as_numpy(ref)
    rc = _lib.fdl4_decode(buf.ctypes.data, buf.size, ref.ctypes.data if ref is not None else None, a.ctypes.data, a.size, threads or THREADS)
    if rc: raise RuntimeError("fdl4_decode failed (%d)" % rc)
    return _from_numpy(a, dtype)

MAGIC = b"FDLS0001"
def save_state(path, state, prev=None, threads=None, fsync=False):
    """returns (file bytes, raw bytes). File: magic, payloads, JSON footer, footer length."""
    threads = threads or THREADS; meta = []; raw_total = 0
    with open(path, "wb") as f:
        f.write(MAGIC)
        for name, t in state.items():
            a, dt = _as_numpy(t); raw_total += a.nbytes; e = {"name": name, "dtype": dt, "shape": list(a.shape), "off": f.tell()}
            if dt in _W and a.size:
                ref = None
                if prev is not None and name in prev:
                    r, rdt = _as_numpy(prev[name])
                    if rdt == dt and r.shape == a.shape: ref = r
                out, ln = _encode_into(a, _W[dt], ref, threads if a.size >= (1 << 18) else 1)
                f.write(memoryview(out)[:ln]); e.update(kind="fdl4", len=ln, ref=ref is not None)
            else:
                f.write(memoryview(a).cast("B") if a.size else b""); e.update(kind="raw", len=a.nbytes, ref=False)
            meta.append(e)
        foot = json.dumps(meta).encode(); f.write(foot); f.write(struct.pack("<Q", len(foot))); f.flush()
        if fsync: os.fsync(f.fileno())
        size = f.tell()
    return size, raw_total
def load_state(path, prev=None, threads=None):
    threads = threads or THREADS; out = {}
    with open(path, "rb") as f:
        assert f.read(8) == MAGIC, "not an mlcodec state file"
        f.seek(-8, 2); n = struct.unpack("<Q", f.read(8))[0]; f.seek(-8 - n, 2); meta = json.loads(f.read(n))
        for e in meta:
            f.seek(e["off"]); dt = e["dtype"]; a = np.empty(e["shape"], _np_dtype(dt))
            if e["kind"] == "fdl4":
                buf = np.empty(e["len"], np.uint8); f.readinto(memoryview(buf)); ref = None
                if e["ref"]:
                    if prev is None or e["name"] not in prev: raise ValueError("tensor %s was saved against a previous state; pass prev=" % e["name"])
                    ref, _ = _as_numpy(prev[e["name"]])
                rc = _lib.fdl4_decode(buf.ctypes.data, buf.size, ref.ctypes.data if ref is not None else None, a.ctypes.data, a.size, threads if a.size >= (1 << 18) else 1)
                if rc: raise RuntimeError("decode failed for %s (%d)" % (e["name"], rc))
            elif a.size: f.readinto(memoryview(a).cast("B"))
            out[e["name"]] = _from_numpy(a, dt)
    return out

class CheckpointWriter:
    """Keeps one copy of the last saved state in ordinary memory, so each save is coded as a change without touching any old file."""
    def __init__(self, threads=None): self.prev = None; self.threads = threads
    def save(self, path, state, fsync=False):
        r = save_state(path, state, prev=self.prev, threads=self.threads, fsync=fsync)
        self.prev = {k: _as_numpy(v)[0].copy() if not _is_bf16(v) else _copy_bf16(v) for k, v in state.items()}
        return r
def _is_bf16(v): return isinstance(v, Bf16Array) or (not isinstance(v, np.ndarray) and "bfloat16" in str(v.dtype))
def _copy_bf16(v): return v.copy() if isinstance(v, Bf16Array) else v.detach().cpu().clone()

if __name__ == "__main__":                      # self-test
    rng = np.random.default_rng(0); old = {"w": rng.standard_normal((300, 4096)).astype(np.float32), "h": rng.standard_normal(70000).astype(np.float16), "ids": np.arange(1000, dtype=np.int64), "empty": np.zeros((0, 3), np.float32)}
    new = {"w": (old["w"] * 1.001 + 1e-4).astype(np.float32), "h": (old["h"] * np.float16(1.01)).astype(np.float16), "ids": old["ids"] + 1, "empty": old["empty"]}
    b = compress(new["w"], old["w"]); assert (decompress(b, "float32", new["w"].shape, old["w"]).view(np.int32) == new["w"].view(np.int32)).all()
    s1 = save_state("_t1.fdls", new); s2 = save_state("_t2.fdls", new, prev=old)
    for p, pv in (("_t1.fdls", None), ("_t2.fdls", old)):
        g = load_state(p, prev=pv); assert all(g[k].tobytes() == new[k].tobytes() and g[k].shape == new[k].shape for k in new); os.remove(p)
    w = CheckpointWriter(); w.save("_a.fdls", old); sz = w.save("_b.fdls", new); g = load_state("_b.fdls", prev=old); assert all(g[k].tobytes() == new[k].tobytes() for k in new); os.remove("_a.fdls"); os.remove("_b.fdls")
    try:
        import torch
        tb = {"x": torch.randn(200, 300).to(torch.bfloat16), "y": torch.randn(50000)}; tn = {"x": (tb["x"].float() * 1.01).to(torch.bfloat16), "y": tb["y"] + 1e-3}
        save_state("_c.fdls", tn, prev=tb); g = load_state("_c.fdls", prev=tb); os.remove("_c.fdls")
        assert torch.equal(g["x"].view(torch.int16), tn["x"].view(torch.int16)) and g["y"].tobytes() == tn["y"].numpy().tobytes(); print("torch tensors (bfloat16, float32): ok")
    except ImportError: print("torch not installed: skipped the torch part")
    print("self-test passed: single %d bytes, against previous %d bytes, raw %d bytes" % (s1[0], s2[0], s1[1]))
