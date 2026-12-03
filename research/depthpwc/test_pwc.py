#!/usr/bin/env python3
"""Plain-script test harness for the C port of pwc_coder.py.

Builds pwc.c into a shared library, loads it with ctypes, and checks
byte-for-byte identity with pwc_coder.encode plus lossless round-trips,
robustness on damaged streams, and reports encode speed. No pytest.
"""
import os
import subprocess
import sys
import time

import numpy as np

import pwc_coder

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 12345  # fixed seed for np.random.default_rng

# ---------------------------------------------------------------- build/load

def build():
    if os.name == "nt":
        libname = "pwc.dll"
        extra = []
    else:
        libname = "libpwc.so"
        extra = ["-fPIC"]
    out = os.path.join(HERE, libname)
    src = os.path.join(HERE, "pwc.c")
    cmd = [sys.executable, "-m", "ziglang", "cc", "-O2", "-shared", *extra, "-o", out, src]
    print("building:", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
    if r.returncode != 0:
        sys.stderr.write("BUILD FAILED: pwc.c did not compile\n")
        sys.stderr.write(r.stdout or "")
        sys.stderr.write(r.stderr or "")
        sys.exit(1)
    return out


def load(path):
    import ctypes
    lib = ctypes.CDLL(path)
    lib.pwc_enc.restype = ctypes.c_size_t
    lib.pwc_enc.argtypes = [
        ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
    ]
    lib.pwc_dec.restype = ctypes.c_int
    lib.pwc_dec.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
    ]
    return lib, ctypes


LIB = None
CT = None


def c_enc(idx):
    idx = np.ascontiguousarray(idx, dtype=np.int64)
    F, H, W = idx.shape
    n = idx.size
    cap = max(n * 3 + 1024, 1)
    buf = np.zeros(cap, np.uint8)
    written = LIB.pwc_enc(
        idx.ctypes.data_as(CT.POINTER(CT.c_int64)), F, H, W,
        buf.ctypes.data_as(CT.POINTER(CT.c_uint8)), cap,
    )
    if written == 0:
        raise AssertionError("pwc_enc returned 0 (cap too small or memory error)")
    if written > cap:
        raise AssertionError("pwc_enc wrote past capacity")
    return buf[:written].tobytes()


def c_dec(blob, F, H, W):
    data = np.frombuffer(blob, np.uint8)
    out = np.zeros((F, H, W), np.int64)
    n = len(data)
    src = data.ctypes.data_as(CT.POINTER(CT.c_uint8))
    rc = LIB.pwc_dec(src, n, F, H, W, out.ctypes.data_as(CT.POINTER(CT.c_int64)))
    if rc not in (0, -1):
        raise AssertionError(f"pwc_dec returned unexpected {rc}")
    return out, rc


# ------------------------------------------------------------ test scenes

def staircase(F, H, W):
    f = np.arange(F)[:, None, None]
    y = np.arange(H)[None, :, None]
    x = np.arange(W)[None, None, :]
    return (1 + ((x + 3 * y + 5 * f) // 7) % 900).astype(np.int64)


def add_rect_holes(idx, frac, rng):
    """Set ~frac of pixels to 0 in random rectangles."""
    F, H, W = idx.shape
    out = idx.copy()
    target = int(round(frac * out.size))
    guard = 0
    while np.count_nonzero(out == 0) < target:
        guard += 1
        if guard > 100000:
            break
        f = int(rng.integers(0, F))
        x0 = int(rng.integers(0, W)); x1 = int(rng.integers(0, W))
        y0 = int(rng.integers(0, H)); y1 = int(rng.integers(0, H))
        xa, xb = sorted((x0, x1)); ya, yb = sorted((y0, y1))
        out[f, ya:yb + 1, xa:xb + 1] = 0
    return out


def build_inputs():
    rng = np.random.default_rng(SEED)

    # staircase scenes F=3 H=60 W=80, 30% holes in random rectangles
    s1 = add_rect_holes(staircase(3, 60, 80), 0.30, rng)

    # same, with 5% of valid pixels replaced by random levels in 1..3000
    s2 = s1.copy()
    flat = s2.reshape(-1)
    valid = np.flatnonzero(flat > 0)
    k = int(round(0.05 * len(valid)))
    if k > 0:
        pick = rng.choice(valid, size=k, replace=False)
        flat[pick] = rng.integers(1, 3001, size=k)

    # random noise: levels uniform 1..40, 10% holes, F=2 H=33 W=47
    noise = rng.integers(1, 41, size=(2, 33, 47)).astype(np.int64)
    noise[rng.random((2, 33, 47)) < 0.10] = 0

    tests = [
        ("staircase scenes + holes", s1),
        ("staircase + 5% random levels (escape)", s2),
        ("random noise", noise),
        ("all holes", np.zeros((2, 8, 9), np.int64)),
        ("all one level", np.ones((1, 10, 10), np.int64)),
        ("single pixel value 0", np.zeros((1, 1, 1), np.int64)),
        ("single pixel value 5", np.full((1, 1, 1), 5, np.int64)),
        ("large staircase F=4 H=240 W=320", staircase(4, 240, 320)),
    ]
    return rng, s1, tests


# ------------------------------------------------------------ checks

def check_group(name, idx):
    idx = np.ascontiguousarray(idx, dtype=np.int64)
    F, H, W = idx.shape

    # numba prototype reference
    ref = pwc_coder.encode(idx)

    # (a) pwc_enc bytes == pwc_coder.encode bytes
    got = c_enc(idx)
    if got != ref:
        off = first_diff(ref, got)
        raise AssertionError(
            f"{name}: pwc_enc != pwc_coder.encode; first differing byte offset {off} "
            f"(len {len(ref)} vs {len(got)})")

    # (b) pwc_dec of those bytes == idx
    d_c, rc = c_dec(got, F, H, W)
    if rc != 0:
        raise AssertionError(f"{name}: pwc_dec returned {rc}")
    if not np.array_equal(d_c, idx):
        raise AssertionError(f"{name}: pwc_dec round-trip mismatch")

    # (c) pwc_coder.decode of those bytes == idx
    d_py = pwc_coder.decode(got, F, H, W)
    if not np.array_equal(d_py, idx):
        raise AssertionError(f"{name}: pwc_coder.decode round-trip mismatch")

    print(f"[PASS] {name}")
    return ref


def first_diff(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n if len(a) != len(b) else None


def damaged_streams(name, idx, stream, rng):
    F, H, W = idx.shape
    data = np.frombuffer(stream, np.uint8)
    L = len(data)
    for i in range(300):
        op = int(rng.integers(0, 3))
        if op == 0:
            # flip a random bit
            d = data.copy()
            pos = int(rng.integers(0, L)); bit = int(rng.integers(0, 8))
            d[pos] ^= (1 << bit)
        elif op == 1:
            # truncate at a random position
            pos = int(rng.integers(0, L + 1))
            d = data[:pos].copy()
        else:
            # overwrite 4 random bytes
            d = data.copy()
            for _ in range(4):
                p = int(rng.integers(0, L)); v = int(rng.integers(0, 256))
                d[p] = v
        blob = d.tobytes()
        # must return without crashing; any output acceptable
        c_dec(blob, F, H, W)
    print(f"[PASS] {name} (300 damaged copies, no crash)")


def speed_report(name, idx):
    idx = np.ascontiguousarray(idx, dtype=np.int64)
    F, H, W = idx.shape
    pix = idx.size / 1e6

    # numba: warm up first call (exclude first-call compile), then time
    pwc_coder.encode(idx)
    t0 = time.perf_counter(); pwc_coder.encode(idx); t1 = time.perf_counter()
    numba_s = t1 - t0

    # C
    n = idx.size
    cap = max(n * 3 + 1024, 1)
    buf = np.zeros(cap, np.uint8)
    src = idx.ctypes.data_as(CT.POINTER(CT.c_int64))
    dst = buf.ctypes.data_as(CT.POINTER(CT.c_uint8))
    t0 = time.perf_counter()
    LIB.pwc_enc(src, F, H, W, dst, cap)
    t1 = time.perf_counter()
    c_s = t1 - t0

    c_mps = pix / c_s if c_s > 0 else float("inf")
    nb_mps = pix / numba_s if numba_s > 0 else float("inf")
    print(f"[SPEED] {name}: C {c_mps:.2f} Mpix/s, numba {nb_mps:.2f} Mpix/s "
          f"(excluding numba first-call compile; {idx.size} pixels)")


# ------------------------------------------------------------ main

def main():
    global LIB, CT
    path = build()
    LIB, CT = load(path)

    rng, s1, tests = build_inputs()

    print(f"[PASS] built shared library ({os.path.basename(path)})")

    first_stream = None
    for name, idx in tests:
        ref = check_group(name, idx)
        if first_stream is None:
            first_stream = (name, idx, ref)

    # damaged streams on the first staircase input
    name, idx, stream = first_stream
    damaged_streams("damaged streams: " + name, idx, stream, rng)

    # speed on the large case
    large = tests[-1][1]
    speed_report("large case", large)

    print("pwc tests passed")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AssertionError as e:
        sys.stderr.write(f"[FAIL] {e}\n")
        sys.exit(1)
    except Exception as e:  # noqa
        sys.stderr.write(f"[FAIL] {type(e).__name__}: {e}\n")
        sys.exit(1)
