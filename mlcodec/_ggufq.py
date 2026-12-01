"""ctypes wrapper of src_c/ggufq.c (the GGUF repo mode's prediction and code packing), split across threads.
The C library is the only implementation of the prediction, so packing and unpacking agree on every machine."""
import ctypes, os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .gguf_parse import TYPES

TID = {v[0]: k for k, v in TYPES.items()}
_here = os.path.dirname(os.path.abspath(__file__))
_lib = None
_info = {}


def _load():
    names = ["ggufq.dll"] if os.name == "nt" else ["libggufq.so", "libggufq.dylib"]
    for d in (os.environ.get("FDL4_LIB_DIR", ""), os.path.join(_here, "_lib"), _here):
        for nm in names:
            p = os.path.join(d, nm)
            if d and os.path.exists(p):
                lib = ctypes.CDLL(p); P = ctypes.c_void_p; I = ctypes.c_int; L = ctypes.c_int64
                lib.gq_info.argtypes = [I, P]; lib.gq_info.restype = I
                lib.gq_encode.argtypes = [I, P, L, P, P]; lib.gq_encode.restype = L
                lib.gq_decode.argtypes = [I, P, L, P, P]; lib.gq_decode.restype = I
                lib.gq_dequant.argtypes = [I, P, L, P]; lib.gq_dequant.restype = I
                lib.gq_init.argtypes = []; lib.gq_init.restype = None
                lib.gq_init()
                return lib
    raise OSError("mlcodec.gguf_repo: the ggufq library was not found next to the package; reinstall, or run build_lib.py")


def lib():
    global _lib
    if _lib is None: _lib = _load()
    return _lib


def supported(ty):
    return ty in TID and info(ty) is not None


def info(ty):
    """(block bytes, weights per block, integer codes per block) or None"""
    if ty not in _info:
        o = np.zeros(4, np.int32)
        _info[ty] = None if ty not in TID or lib().gq_info(TID[ty], o.ctypes.data) else (int(o[0]), int(o[1]), int(o[2]))
    return _info[ty]


def _parts(n, threads):
    k = max(1, min(threads or os.cpu_count() or 1, n // 256 or 1))
    step = -(-n // k)
    return [(i, min(n, i + step)) for i in range(0, n, step)]


def encode(ty, blocks, ref, threads=None):
    """blocks uint8 (n, block bytes), ref float32 (n, weights) -> residuals int16 (n, codes), count of zeros"""
    bs, wpb, nc = info(ty); n = blocks.shape[0]
    blocks = np.ascontiguousarray(blocks, np.uint8); ref = np.ascontiguousarray(ref, np.float32)
    assert blocks.shape == (n, bs) and ref.shape == (n, wpb)
    res = np.empty((n, nc), np.int16); t = TID[ty]; L = lib()
    def run(ab):
        a, b = ab
        return L.gq_encode(t, blocks[a:b].ctypes.data, b - a, ref[a:b].ctypes.data, res[a:b].ctypes.data)
    with ThreadPoolExecutor(len(_parts(n, threads))) as ex:
        zeros = sum(ex.map(run, _parts(n, threads)))
    return res, int(zeros)


def decode(ty, blocks, ref, res, threads=None):
    """blocks uint8 (n, block bytes) holding the law bytes; writes the code bytes in place"""
    bs, wpb, nc = info(ty); n = blocks.shape[0]
    assert blocks.flags.c_contiguous and blocks.dtype == np.uint8 and blocks.shape == (n, bs)
    ref = np.ascontiguousarray(ref, np.float32); res = np.ascontiguousarray(res, np.int16)
    assert ref.shape == (n, wpb) and res.shape == (n, nc)
    t = TID[ty]; L = lib()
    def run(ab):
        a, b = ab
        return L.gq_decode(t, blocks[a:b].ctypes.data, b - a, ref[a:b].ctypes.data, res[a:b].ctypes.data)
    with ThreadPoolExecutor(len(_parts(n, threads))) as ex:
        list(ex.map(run, _parts(n, threads)))
    return blocks


def dequant(ty, blocks, threads=None):
    bs, wpb, nc = info(ty); n = blocks.shape[0]
    blocks = np.ascontiguousarray(blocks, np.uint8); out = np.empty((n, wpb), np.float32); t = TID[ty]; L = lib()
    def run(ab):
        a, b = ab
        return L.gq_dequant(t, blocks[a:b].ctypes.data, b - a, out[a:b].ctypes.data)
    with ThreadPoolExecutor(len(_parts(n, threads))) as ex:
        list(ex.map(run, _parts(n, threads)))
    return out
