"""pytest tests/  (or: python tests/test_roundtrip.py)"""
import os, sys, json, struct, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mlcodec
from mlcodec import st

def _state(seed, scale=1.0):
    r = np.random.default_rng(seed)
    return {"w32": (r.standard_normal((257, 1031)) * 0.02 * scale).astype(np.float32), "w16": (r.standard_normal(300001) * 0.02 * scale).astype(np.float16),
            "bf": mlcodec.as_bf16((r.standard_normal(70000) * 0.02).astype(np.float32).view(np.uint32) >> 16), "tiny": np.float32([1.5]), "empty": np.zeros((0, 4), np.float32),
            "special": np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1e-45, -1e-45, 3.4e38], np.float32), "ids": np.arange(1000, dtype=np.int64)}
def _bytes(v): return mlcodec._as_numpy(v)[0].tobytes()

def test_tensor_roundtrip():
    a = _state(0)["w32"]; b = (a * np.float32(1.0003) + np.float32(1e-5)).astype(np.float32)
    for level in (0, 1):
        for ref in (None, a):
            for threads in (1, 4):
                c = mlcodec.compress(b, ref, threads=threads, level=level); assert _bytes(mlcodec.decompress(c, b.dtype, b.shape, ref, threads=threads)) == b.tobytes()
def test_state_roundtrip():
    old = _state(1); new = {k: (v if k in ("ids", "empty", "special", "tiny", "bf") else (v * v.dtype.type(1.001)).astype(v.dtype)) for k, v in old.items()}
    with tempfile.TemporaryDirectory() as d:
        for level in (0, 1):
            for prev in (None, old):
                p = os.path.join(d, "s.fdls"); mlcodec.save_state(p, new, prev=prev, level=level); g = mlcodec.load_state(p, prev=prev)
                assert all(_bytes(g[k]) == _bytes(new[k]) for k in new)
        w = mlcodec.CheckpointWriter(); w.save(os.path.join(d, "a.fdls"), old); w.save(os.path.join(d, "b.fdls"), new)
        g = mlcodec.load_state(os.path.join(d, "b.fdls"), prev=old); assert all(_bytes(g[k]) == _bytes(new[k]) for k in new)
def _write_st(path, state):
    h = {}; off = 0; blobs = []
    for k, v in state.items():
        a, dt = mlcodec._as_numpy(v); code = {"float32": "F32", "float16": "F16", "bfloat16": "BF16", "int64": "I64"}[dt]; b = a.tobytes(); h[k] = {"dtype": code, "shape": list(a.shape), "data_offsets": [off, off + len(b)]}; off += len(b); blobs.append(b)
    hb = json.dumps(h).encode(); hb += b" " * (-len(hb) % 8)
    with open(path, "wb") as f: f.write(struct.pack("<Q", len(hb))); f.write(hb); [f.write(b) for b in blobs]
def test_safetensors_file_roundtrip():
    old = _state(2); new = {k: (v if k in ("ids", "empty", "special", "tiny", "bf") else (v * v.dtype.type(1.001)).astype(v.dtype)) for k, v in old.items()}
    with tempfile.TemporaryDirectory() as d:
        a, b, c, r = (os.path.join(d, x) for x in ("old.safetensors", "new.safetensors", "new.fdlt", "back.safetensors")); _write_st(a, old); _write_st(b, new)
        for base in (None, a):
            st.compress_file(b, c, base=base); st.decompress_file(c, r, base=base); assert st.sha256(r) == st.sha256(b)
            g = st.load_file(c, base=base); assert all(_bytes(g[k]) == _bytes(new[k]) for k in new)
def test_awkward_sizes():
    """Every profile, both widths, single and delta, on sizes around the stream count (8) and the block size (2^20).
    Regression: a decoder shortcut once read the tail of a block (size not a multiple of 8) from the wrong stream."""
    r = np.random.default_rng(7); big = 1 << 20
    sizes = list(range(1, 41)) + [255, 256, 257, 4095, 4097, big - 1, big, big + 1, big + 5, big + 9, 2 * big + 3]
    for dt in (np.float16, np.float32):
        base = (r.standard_normal(max(sizes)) * 0.02).astype(dt); nxt = (base * dt(1.01)).astype(dt)
        flat = np.full(max(sizes), dt(0.5), dt)                                  # one symbol only: the shortest possible codes
        for n in sizes:
            for level in (0, 1, 2):
                for a, ref in ((nxt[:n], None), (nxt[:n], base[:n]), (flat[:n], None), (flat[:n], base[:n])):
                    for threads in ((1, 3) if n > big else (1,)):
                        c = mlcodec.compress(a, ref, threads=threads, level=level)
                        b = mlcodec.decompress(c, a.dtype, a.shape, ref, threads=threads)
                        assert np.asarray(b).tobytes() == a.tobytes(), (dt.__name__, n, level, ref is not None, threads)
def test_bytes_do_not_depend_on_threads():
    """The coded bytes are a function of the input and the level only: not of the thread count or of thread timing."""
    r = np.random.default_rng(11); n = 9 * (1 << 20) + 12345
    old = (r.standard_normal(n) * 0.02).astype(np.float32); new = (old * np.float32(1.002)).astype(np.float32)
    for level in (0, 1):
        for ref in (None, old):
            first = mlcodec.compress(new, ref, threads=1, level=level)
            for threads in (2, 3, 5, 8, 12):
                for _ in range(3):
                    assert mlcodec.compress(new, ref, threads=threads, level=level) == first, (level, ref is not None, threads)
if __name__ == "__main__":
    test_tensor_roundtrip(); test_awkward_sizes(); test_bytes_do_not_depend_on_threads(); test_state_roundtrip(); test_safetensors_file_roundtrip(); print("all tests passed")
