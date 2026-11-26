"""pytest tests/  (or: python tests/test_reference_blocks.py)      NumPy only.

Blocks coded against a reference when little has changed: a tensor identical to its reference, a few values changed,
whole rows changed. The unchanged values are marked and only the changed ones are coded (block mode 11)."""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mlcodec


def _rt(a, ref, level=0, threads=1):
    c = mlcodec.compress(a, ref, threads=threads, level=level)
    b = mlcodec.decompress(c, a.dtype, a.shape, ref=ref, threads=threads)
    assert np.asarray(b).tobytes() == a.tobytes()
    return len(c) / a.nbytes


def _cases(dtype, n, r):
    base = (r.standard_normal(n) * 0.02).astype(dtype); u = base.view(np.uint16 if dtype == np.float16 else np.uint32)
    def bump(mask, hi): x = u.copy(); x[mask] += r.integers(1, hi, int(mask.sum())).astype(u.dtype); return x.view(dtype)
    rows = np.repeat(r.random(n // 512 + 1) < 0.3, 512)[:n]
    return base, {"same": base.copy(), "2% changed": bump(r.random(n) < 0.02, 3), "30% changed": bump(r.random(n) < 0.3, 4), "60% changed": bump(r.random(n) < 0.6, 4),
                  "90% changed": bump(r.random(n) < 0.9, 4), "30% of the rows": bump(rows, 200), "one value": bump(np.arange(n) == n // 3, 2), "last value": bump(np.arange(n) == n - 1, 2)}


def test_unchanged_values_are_marked():
    r = np.random.default_rng(12)
    for dtype in (np.float16, np.float32):
        base, cases = _cases(dtype, 1_300_011, r)                                           # two blocks, the second one short
        for level in (0, 1):
            sizes = {k: _rt(v, base, level) for k, v in cases.items()}
            assert sizes["same"] < 1e-4 and sizes["one value"] < 2e-3 and sizes["last value"] < 2e-3, sizes
            assert sizes["2% changed"] < 0.03 and sizes["30% changed"] < 0.16 and sizes["30% of the rows"] < 0.30, sizes
            assert sizes["2% changed"] < sizes["30% changed"] < sizes["60% changed"] and sizes["30% changed"] < sizes["90% changed"], sizes   # 60% and 90% need not be in order: with nearly every value moved the "unchanged" case stops being special
        for k, v in cases.items():
            assert _rt(v, base, 0, threads=3) == _rt(v, base, 0, threads=1), k              # same bytes for any thread count
    for n in (1, 7, 8, 9, 255, 256, 257, 1000, 16383, 16385):                               # sizes around the switch-on points
        for dtype in (np.float16, np.float32):
            base, cases = _cases(dtype, max(n, 2), r)
            for k, v in cases.items(): _rt(v[:n], base[:n], 0); _rt(v[:n], base[:n], 1)


def test_fast_profile_is_fast_on_small_changes():
    """Not a benchmark: only that a tensor equal to its reference no longer takes longer than an ordinary difference."""
    r = np.random.default_rng(13); n = 6_000_000
    base = (r.standard_normal(n) * 0.02).astype(np.float16); other = (base.astype(np.float32) * np.float32(1.01)).astype(np.float16)
    def best(f):
        b = 1e9
        for _ in range(3):
            t = time.perf_counter(); f(); b = min(b, time.perf_counter() - t)
        return b
    c_same, c_diff = mlcodec.compress(base, base, threads=1), mlcodec.compress(other, base, threads=1)
    t_same = best(lambda: mlcodec.decompress(c_same, base.dtype, base.shape, ref=base, threads=1))
    t_diff = best(lambda: mlcodec.decompress(c_diff, base.dtype, base.shape, ref=base, threads=1))
    assert t_same < t_diff, (t_same, t_diff)
    print("decode of a tensor equal to its reference: %.0f MB/s; of an ordinary difference: %.0f MB/s" % (base.nbytes / 1e6 / t_same, base.nbytes / 1e6 / t_diff))


def test_small_steps():
    """A light fine-tune: most values move, but only by a step or two (next representable numbers). The compact
    profile keeps whichever of its forms is smallest; the fast profile uses the byte code only for the tiniest steps
    (the byte code ignores the size of the number, which real fine-tunes do not: see enc_small in the C source)."""
    r = np.random.default_rng(15)
    for dtype, ut in ((np.float16, np.uint16), (np.float32, np.uint32)):
        n = 1_200_007; base = (r.standard_normal(n) * 0.02).astype(dtype); u = base.view(ut); top = np.iinfo(ut).max >> 1
        o = (u ^ np.where(u >> (u.itemsize * 8 - 1), top, 0).astype(ut)).astype(np.int64)             # ordered integers
        def moved(steps, p):
            x = (o + r.choice(np.array(steps), n, p=p)).astype(ut); return (x ^ np.where(x >> (x.itemsize * 8 - 1), top, 0).astype(ut)).astype(ut).view(dtype)
        light = moved([-2, -1, 0, 1, 2], [0.05, 0.30, 0.30, 0.30, 0.05]); wide = moved([-3, -2, -1, 0, 1, 2, 3], [0.03, 0.12, 0.30, 0.10, 0.30, 0.12, 0.03])
        far = light.copy().view(ut); far[::5000] ^= ut(1 << 9); far = far.view(dtype)                 # a few values that jumped far
        bits = base.itemsize * 8
        for name, x, limit in (("light", light, 2.2), ("wide", wide, 2.6), ("with far jumps", far, 2.3)):
            f, c = _rt(x, base, 0), _rt(x, base, 1)
            assert c * bits < limit and f * bits < limit + 1.0 and c <= f * 1.0001, (dtype, name, f * bits, c * bits)   # compact: about two bits per value, and never larger than fast
            assert _rt(x, base, 0, threads=3) == f
        for nn in (15, 16, 17, 255, 256, 257, 4097): _rt(light[:nn], base[:nn], 0); _rt(light[:nn], base[:nn], 1)


def _write_st(path, tensors):
    """a minimal safetensors file: {name: (dtype code, numpy array of the stored bits)}"""
    import json, struct
    head = {}; off = 0; blobs = []
    for name, (code, a) in tensors.items():
        b = np.ascontiguousarray(a).tobytes(); head[name] = {"dtype": code, "shape": list(a.shape), "data_offsets": [off, off + len(b)]}; off += len(b); blobs.append(b)
    hb = json.dumps(head).encode(); hb += b" " * (-len(hb) % 8)
    with open(path, "wb") as f: f.write(struct.pack("<Q", len(hb))); f.write(hb); [f.write(b) for b in blobs]


def test_reference_of_another_float_type():
    """A fine-tune stored in float16 or float32 against a base stored in bfloat16 (and the other way round)."""
    import tempfile
    from mlcodec import st, torch_ckpt as tc
    r = np.random.default_rng(14); n = 400_000
    base32 = (r.standard_normal(n) * 0.02).astype(np.float32)
    base_bf = mlcodec._cast_ref(base32, "float32", "bfloat16")                                  # int16 bit patterns
    assert mlcodec._cast_ref(base_bf, "bfloat16", "float32").view(np.uint32).max() & 0xFFFF == 0  # widening is exact: low halves zero
    tuned32 = (mlcodec._cast_ref(base_bf, "bfloat16", "float32") * (1 + 1e-3 * r.standard_normal(n).astype(np.float32))).astype(np.float32)
    tuned16 = tuned32.astype(np.float16); tuned_bf = mlcodec.as_bf16(mlcodec._cast_ref(tuned32, "float32", "bfloat16"))
    pairs = [("float16 against bfloat16", tuned16, mlcodec.as_bf16(base_bf)), ("float32 against bfloat16", tuned32, mlcodec.as_bf16(base_bf)),
             ("bfloat16 against float32", tuned_bf, base32), ("float16 against float32", tuned16, base32)]
    with tempfile.TemporaryDirectory() as d:
        for label, new, old in pairs:
            f, g = os.path.join(d, "a.fdls"), os.path.join(d, "b.fdls")
            with_ref, _ = mlcodec.save_state(f, {"w": new}, prev={"w": old}); alone, _ = mlcodec.save_state(g, {"w": new})
            assert with_ref < 0.9 * alone, (label, with_ref, alone)
            got = mlcodec.load_state(f, prev={"w": old})["w"]
            assert mlcodec._as_numpy(got)[0].tobytes() == mlcodec._as_numpy(new)[0].tobytes(), label   # bfloat16 comes back as a torch tensor when torch is installed
            try: mlcodec.load_state(f, prev={"w": new}); raise AssertionError("a reference of the wrong type was accepted: " + label)
            except ValueError: pass
            # the checkpoint container
            a, _ = tc.torch_save(f, {"m": {"w": new}}, prev={"m": {"w": old}}); b, _ = tc.torch_save(g, {"m": {"w": new}})
            assert a < 0.9 * b, (label, a, b)
            assert mlcodec._as_numpy(tc.torch_load(f, prev={"m": {"w": old}})["m"]["w"])[0].tobytes() == mlcodec._as_numpy(new)[0].tobytes(), label
        # the safetensors wrapper: the output file must be the input file, byte for byte
        code = {np.dtype(np.float16): "F16", np.dtype(np.float32): "F32"}
        for label, new, old, ncode, ocode in (("F16 against BF16", tuned16, base_bf, "F16", "BF16"), ("F32 against BF16", tuned32, base_bf, "F32", "BF16"), ("BF16 against F32", np.asarray(tuned_bf), base32, "BF16", "F32")):
            src, bas, out, back = (os.path.join(d, x) for x in ("ft.safetensors", "base.safetensors", "ft.fdlt", "back.safetensors"))
            _write_st(src, {"w": (ncode, new), "ids": ("I64", np.arange(7, dtype=np.int64))}); _write_st(bas, {"w": (ocode, old)})
            c1, raw = st.compress_file(src, out, base=bas); c0, _ = st.compress_file(src, os.path.join(d, "alone.fdlt"))
            assert c1 < 0.9 * c0, (label, c1, c0)
            st.decompress_file(out, back, base=bas)
            assert open(back, "rb").read() == open(src, "rb").read(), label
    x = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1e-40, 3.4e38, 1.0000001, 65520.0, 1e-8], np.float32)   # special values through every conversion
    for src in ("float32", "float16", "bfloat16"):
        a = mlcodec._cast_ref(x, "float32", src)
        for dst in ("float32", "float16", "bfloat16"):
            b = mlcodec._cast_ref(a, src, dst); assert b.shape == a.shape and b.dtype == mlcodec._np_dtype(dst)
    assert np.array_equal(mlcodec._cast_ref(np.array([1.0, 1.0 + 2 ** -8, 1.0 + 3 * 2 ** -8], np.float32), "float32", "bfloat16").view(np.uint16), np.array([0x3F80, 0x3F80, 0x3F82], np.uint16))   # ties go to the even neighbour


if __name__ == "__main__":
    test_unchanged_values_are_marked(); test_fast_profile_is_fast_on_small_changes(); test_small_steps(); test_reference_of_another_float_type(); print("reference-block tests passed")
