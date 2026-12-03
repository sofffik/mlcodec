"""Our reimplementation of ULPack (arXiv 2610.14184) from the paper's text: build ulp.c next to this file and call it.

    import ulp
    blob = ulp.encode(x, y, "bfloat16")        # x = target, y = reference: numpy uint16 / uint32 arrays of bit patterns
    back = ulp.decode(blob, y)                 # numpy array, same dtype and shape as y
    assert back.tobytes() == x.tobytes()

kind is "bfloat16", "float16" or "float32". It must be given for 16-bit arrays, because the context of the coder is
the exponent FIELD of the reference value: 8 bits in bfloat16, 5 bits in IEEE float16 (same array type, uint16).
flags: NO_SHIFT (the paper's v1 coder / "no shift" row), NO_EXP (the paper's ablation without the exponent context).
One thread. Compilers: zig (pip install ziglang) on Windows; clang, then cc, gcc, zig elsewhere; -O3.
"""
import ctypes
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "ulp.c")
KINDS = {"bfloat16": (0, 16), "float16": (1, 16), "float32": (2, 32)}
NO_SHIFT, NO_EXP = 1, 2
_lib = None


def libpath(tag=""):
    base = "ulp" + tag
    return os.path.join(HERE, {"win32": base + ".dll", "darwin": "lib" + base + ".dylib"}.get(sys.platform, "lib" + base + ".so"))


def build(force=False, extra=(), tag=""):
    """Compile ulp.c if the library is missing or older than the source. Returns the path of the library."""
    out = libpath(tag)
    if not force and os.path.exists(out) and os.path.getmtime(out) >= os.path.getmtime(SRC):
        return out
    zig = [sys.executable, "-m", "ziglang", "cc"]
    compilers = [zig] if sys.platform == "win32" else [["clang"], ["cc"], ["gcc"], zig]
    flags = ["-O3", "-shared", "-fvisibility=hidden"] + ([] if sys.platform == "win32" else ["-fPIC"]) + list(extra) + ["-o", out, SRC]
    errors = []
    for cc in compilers:
        try:
            r = subprocess.run(cc + flags, capture_output=True, text=True)
        except OSError as e:
            errors.append("%s: %s" % (cc[0], e)); continue
        if r.returncode == 0 and os.path.exists(out):
            for ext in (".lib", ".pdb", ".exp"):                # by-products of a Windows build
                side = os.path.splitext(out)[0] + ext
                if os.path.exists(side):
                    os.remove(side)
            return out
        errors.append("%s: %s" % (" ".join(cc), r.stderr.strip()[-2000:]))
    raise RuntimeError("could not build ulp.c:\n" + "\n".join(errors))


def load(path=None):
    """The ctypes library (built on first use)."""
    global _lib
    if path is None and _lib is not None:
        return _lib
    L = ctypes.CDLL(path or build())
    v, z, i = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
    L.ulp_bound.restype = z; L.ulp_bound.argtypes = [i, z]
    L.ulp_encode.restype = z; L.ulp_encode.argtypes = [i, v, v, z, v, z]
    L.ulp_encode_ex.restype = z; L.ulp_encode_ex.argtypes = [i, i, v, v, z, v, z]
    L.ulp_decode.restype = i; L.ulp_decode.argtypes = [i, v, z, v, v, z]
    L.ulp_stats.restype = i; L.ulp_stats.argtypes = [v, z, v]
    if path is None:
        _lib = L
    return L


def _width(a):
    if a.dtype == np.uint16:
        return 16
    if a.dtype == np.uint32:
        return 32
    raise TypeError("bit patterns must be uint16 or uint32 arrays, got %s" % a.dtype)


def bound(width, n):
    return load().ulp_bound(width, n)


def encode(x, y, kind=None, flags=0, lib=None):
    """Code target x against reference y (equal shapes, uint16 or uint32 bit patterns). Returns bytes."""
    L = lib or load()
    x = np.ascontiguousarray(x); y = np.ascontiguousarray(y); w = _width(x)
    if x.dtype != y.dtype or x.shape != y.shape:
        raise ValueError("target and reference must have the same type and shape")
    if kind is None:
        if w == 16:
            raise ValueError('kind is required for 16-bit data: "bfloat16" or "float16"')
        kind = "float32"
    fmt, kw = KINDS[kind]
    if kw != w:
        raise ValueError("%s needs %d-bit patterns" % (kind, kw))
    cap = L.ulp_bound(w, x.size)
    out = np.empty(cap, np.uint8)
    got = L.ulp_encode_ex(fmt, flags, x.ctypes.data, y.ctypes.data, x.size, out.ctypes.data, cap)
    if not got:
        raise RuntimeError("ulp_encode failed")
    return out[:got].tobytes()


def decode(blob, y, out=None, lib=None):
    """Rebuild the target from blob and reference y. Raises ValueError if the blob is damaged or does not fit y."""
    L = lib or load()
    y = np.ascontiguousarray(y); w = _width(y)
    buf = np.frombuffer(blob, np.uint8)
    if out is None:
        out = np.empty(y.shape, y.dtype)
    if L.ulp_decode(w, buf.ctypes.data, buf.size, y.ctypes.data, out.ctypes.data, y.size):
        raise ValueError("ulp_decode failed: damaged blob or wrong reference size / width")
    return out


def stats(blob, lib=None):
    """Bytes inside a blob: header, the three coded sections, raw tail, and the tables alone."""
    L = lib or load()
    buf = np.frombuffer(blob, np.uint8); st = (ctypes.c_uint64 * 8)()
    if L.ulp_stats(buf.ctypes.data, buf.size, st):
        raise ValueError("not a ULPK blob")
    return {"header": st[0], "lengths": st[1], "q1": st[2], "q2": st[3], "raw_tail": st[4], "tables": st[5], "count": st[6], "flags": st[7]}


if __name__ == "__main__":
    print(build(force="--force" in sys.argv))
