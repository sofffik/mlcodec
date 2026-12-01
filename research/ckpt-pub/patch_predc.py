"""Predicted references computed in the C library and across threads (round 32: prediction made saving 40-75% and loading
32-90% slower, because it ran in NumPy on one thread). The NumPy form stays as the reference implementation and fallback."""
R = "C:/tmp/mlcodec-pkg/"
def patch(path, pairs):
    s = open(R + path, encoding="utf-8").read()
    for a, b in pairs:
        assert s.count(a) == 1, (path, s.count(a), a[:80]); s = s.replace(a, b)
    open(R + path, "w", encoding="utf-8", newline="\n").write(s)

patch("src_c/fdl4.c", [("FDL4_API uint64_t fdl4_hash64(const void *data, size_t len) { return hash64((const uint8_t *)data, len); }\n",
'''FDL4_API uint64_t fdl4_hash64(const void *data, size_t len) { return hash64((const uint8_t *)data, len); }
/* ---- predicted references for checkpoint state (used by the Python package's checkpoint writer and reader) ----
   kind 0: out = (float)((double)ref * c)
   kind 1: ref multiplied `steps` times by (float)c, every product rounded to float
   kind 2: `steps` times x = (float)((double)x - c * (double)x); for a c that is a float value the product is exact in
           double, so the result does not depend on whether the compiler fuses the two operations
   then, with has_floor, values below `floor` are raised to it (a NaN stays a NaN).
   Only IEEE operations with one rounding each, 4096 values at a time so the steps run in the cache: the same bits on
   every machine and for every split of the array into calls. Returns 0, or 1 for arguments that make no sense. */
FDL4_API int fdl4_predict(int kind, const void *ref, void *out, size_t n, double c, int steps, int has_floor, float floor)
{
    const float *restrict r = (const float *)ref; float *restrict o = (float *)out; const float cf = (float)c; size_t i, b, m; int s;
    if (kind < 0 || kind > 2 || steps < 1 || (n && (!ref || !out))) return 1;
    for (b = 0; b < n; b += 4096) {
        m = n - b < 4096 ? n - b : 4096;
        if (kind == 0) for (i = 0; i < m; i++) o[b + i] = (float)((double)r[b + i] * c);
        else if (kind == 1) {
            for (i = 0; i < m; i++) o[b + i] = r[b + i] * cf;
            for (s = 1; s < steps; s++) for (i = 0; i < m; i++) o[b + i] = o[b + i] * cf;
        } else {
            for (i = 0; i < m; i++) o[b + i] = (float)((double)r[b + i] - c * (double)r[b + i]);
            for (s = 1; s < steps; s++) for (i = 0; i < m; i++) o[b + i] = (float)((double)o[b + i] - c * (double)o[b + i]);
        }
        if (has_floor) for (i = 0; i < m; i++) o[b + i] = o[b + i] < floor ? floor : o[b + i];
    }
    return 0;
}
''')])

patch("mlcodec/torch_ckpt.py", [
("import copy\nimport hashlib\n", "import copy\nimport ctypes\nimport hashlib\n"),
("from . import (Bf16Array, THREADS, _SMALL, _W, _as_numpy, _check_blob,", "from concurrent.futures import ThreadPoolExecutor\n\nfrom . import (Bf16Array, THREADS, _SMALL, _W, _as_numpy, _check_blob, _lib,"),
('''    limit = {"pow": 1, "mul32": _REPLAY_MUL, "fma": _REPLAY_FMA}.get(kind) if isinstance(kind, str) else None
    if limit is None or not 0.0 < c < 1.0 or not 1 <= steps <= limit:
        raise ValueError("tensor %s has an invalid prediction record" % tid)
''', '''    limit = {"pow": 1, "mul32": _REPLAY_MUL, "fma": _REPLAY_FMA}.get(kind) if isinstance(kind, str) else None
    if limit is None or not 0.0 < c < 1.0 or not 1 <= steps <= limit:
        raise ValueError("tensor %s has an invalid prediction record" % tid)
    if kind != "pow" and float(np.float32(c)) != c:    # the replayed constant is a float32 value
        raise ValueError("tensor %s has an invalid prediction record" % tid)
'''),
('''def _predict(ref, pred):
    """The reference a prediction record stands for. Only IEEE multiplications, subtractions and float64 -> float32
    roundings on values taken from the record, so every machine gets the same bits."""
    kind, c, steps = _check_pred(pred)
''', '''try:
    _lib.fdl4_predict.restype = ctypes.c_int
    _lib.fdl4_predict.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_float]
    _HAVE_PREDICT = True
except AttributeError:                                 # a library built before 0.2.12
    _HAVE_PREDICT = False
_PRED_KIND = {"pow": 0, "mul32": 1, "fma": 2}
_pred_pool = None


def _predict(ref, pred, threads=None):
    """The reference a prediction record stands for, computed by the C library on several threads. Same bits as
    _predict_np, the plain NumPy form kept as the definition and as the fallback."""
    global _pred_pool
    kind, c, steps = _check_pred(pred)
    r = np.ascontiguousarray(ref)
    if not _HAVE_PREDICT or r.dtype != np.float32:
        return _predict_np(ref, pred)
    flat = r.reshape(-1)
    n = flat.size
    out = np.empty(n, np.float32)
    floor = float.fromhex(pred["floor"]) if "floor" in pred else None
    src, dst, code = flat.ctypes.data, out.ctypes.data, _PRED_KIND[kind]

    def run(part):
        lo, hi = part
        if _lib.fdl4_predict(code, src + 4 * lo, dst + 4 * lo, hi - lo, c, steps, int(floor is not None), floor or 0.0):
            raise ValueError("prediction record rejected by the library")

    t = max(1, min(threads or THREADS, n >> 17))        # 512 KB of values per thread at least
    if t == 1:
        run((0, n))
    else:
        if _pred_pool is None:
            _pred_pool = ThreadPoolExecutor(max_workers=THREADS)
        cut = [n * i // t // 4096 * 4096 for i in range(t)] + [n]
        list(_pred_pool.map(run, zip(cut[:-1], cut[1:])))
    return out.reshape(ref.shape)


def _predict_np(ref, pred):
    """The reference a prediction record stands for. Only IEEE multiplications, subtractions and float64 -> float32
    roundings on values taken from the record, so every machine gets the same bits."""
    kind, c, steps = _check_pred(pred)
'''),
])

t = R + "tests/test_checkpoint_parts.py"; s = open(t, encoding="utf-8").read()
new = '''def test_library_prediction_equals_numpy():
    """The C form of every prediction kind gives the bits of the NumPy definition, for any split across threads."""
    r = np.random.default_rng(8)
    x = (r.standard_normal(1_300_007) * np.exp(r.uniform(-40, 20, 1_300_007))).astype(np.float32)
    x[:9] = [0.0, -0.0, np.inf, -np.inf, np.nan, 1e-45, -1e-45, 3.4e38, 1e-38]            # zeros, infinities, a NaN, subnormals, the largest
    cases = [{"kind": "pow", "c": (0.999 ** 37).hex()}, {"kind": "pow", "c": (0.5).hex(), "floor": float(np.float32(1e-8)).hex()}]
    for steps in (1, 2, 7, 64, 256):
        cases.append({"kind": "mul32", "c": float(np.float32(0.999)).hex(), "steps": steps})
        cases.append({"kind": "mul32", "c": float(np.float32(1 - 1e-7)).hex(), "steps": steps, "floor": float(np.float32(1e-8)).hex()})
    for steps in (1, 3, 10, 64):
        cases.append({"kind": "fma", "c": float(np.float32(0.1)).hex(), "steps": steps})
        cases.append({"kind": "fma", "c": float(np.float32(0.001)).hex(), "steps": steps, "floor": float(np.float32(1e-12)).hex()})
    if not tc._HAVE_PREDICT:
        print("library without fdl4_predict: comparison skipped"); return
    for cand in cases:
        want = tc._predict_np(x, cand).view(np.uint32)
        for th in (1, 2, 5):
            got = tc._predict(x, cand, threads=th).view(np.uint32)
            assert np.array_equal(got, want), (cand, th, int((got != want).sum()))
        for n in (0, 1, 4095, 4096, 4097, 131073):
            assert np.array_equal(tc._predict(x[:n], cand).view(np.uint32), want[:n]), (cand, n)
    try: tc._predict(x, {"kind": "mul32", "c": (0.999).hex(), "steps": 3}); raise AssertionError("a replay constant that is no float32 value was accepted")
    except ValueError: pass


'''
a = "def test_prediction_records_are_checked():"
assert s.count(a) == 1 and "test_library_prediction_equals_numpy" not in s
s = s.replace(a, new + a)
b = "test_rule_is_found_without_names(); test_prediction_records_are_checked();"
assert s.count(b) == 1; s = s.replace(b, "test_rule_is_found_without_names(); test_library_prediction_equals_numpy(); test_prediction_records_are_checked();")
open(t, "w", encoding="utf-8", newline="\n").write(s)
print("patched")
