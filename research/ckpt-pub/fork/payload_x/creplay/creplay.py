"""ctypes front end of replay.c, plus the per-step scalars the writer computes once and stores with the checkpoint."""
import ctypes, os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
def build(out_dir=HERE):
    lib = os.path.join(out_dir, "replay.dll" if os.name == "nt" else "libreplay.so")
    if os.path.exists(lib): return lib
    flags = ["-O2", "-ffp-contract=off", "-fno-fast-math", "-shared", "-o", lib, os.path.join(HERE, "replay.c")]
    import platform
    if platform.machine().lower() in ("x86_64", "amd64"): flags = ["-mfma"] + flags          # hardware fma instruction
    ccs = [[sys.executable, "-m", "ziglang", "cc"]] if os.name == "nt" else [["clang"], ["cc"], [sys.executable, "-m", "ziglang", "cc"]]
    err = ""
    for cc in ccs:
        try: r = subprocess.run(cc + ([] if os.name == "nt" else ["-fPIC"]) + flags, capture_output=True, text=True)
        except FileNotFoundError as e: err = str(e); continue
        if r.returncode == 0 and os.path.exists(lib): return lib
        err = r.stderr[-400:]
    raise RuntimeError("could not build replay.c: " + err)
_L = None
def lib():
    global _L
    if _L is None:
        _L = ctypes.CDLL(build()); P = ctypes.c_void_p
        for f in (_L.replay_adamw_fused, _L.replay_adamw_foreach): f.argtypes = [ctypes.c_size_t, P, P, P, P, P, P, P, P]; f.restype = None
    return _L
def scalars(kind, lr, beta1, beta2, eps, wd, step):
    """step = the step count AFTER this update (1 for the first update). Computed once by the writer."""
    if kind == "fused":
        bc1 = np.float32(1 - beta1 ** step); bc2s = np.float32(np.sqrt(1 - beta2 ** step)); ss = np.float32(lr / np.float64(bc1))
        return np.array([lr * wd, beta1, 1 - beta1, beta2, 1 - beta2, eps, float(bc2s), float(ss)], np.float64)
    return np.array([1 - lr * wd, 1 - beta1, beta2, 1 - beta2, (1 - beta2 ** step) ** 0.5, -(lr / (1 - beta1 ** step)), eps], np.float32)
def replay(kind, w, m, v, g, sc):
    n = w.size; out = [np.empty(n, np.float32) for _ in range(3)]
    a = [np.ascontiguousarray(x, np.float32) for x in (w, m, v, g)]; s = np.ascontiguousarray(sc)
    f = lib().replay_adamw_fused if kind == "fused" else lib().replay_adamw_foreach
    f(n, *[x.ctypes.data for x in a], s.ctypes.data, *[o.ctypes.data for o in out])
    return out
