p = "C:/tmp/mlcodec-pkg/tests/test_reference_blocks.py"; s = open(p, encoding="utf-8").read()
new = '''def _write_st(path, tensors):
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
            assert np.asarray(got).tobytes() == np.asarray(new).tobytes(), label
            try: mlcodec.load_state(f, prev={"w": new}); raise AssertionError("a reference of the wrong type was accepted: " + label)
            except ValueError: pass
            # the checkpoint container
            a, _ = tc.torch_save(f, {"m": {"w": new}}, prev={"m": {"w": old}}); b, _ = tc.torch_save(g, {"m": {"w": new}})
            assert a < 0.9 * b, (label, a, b)
            assert np.asarray(tc.torch_load(f, prev={"m": {"w": old}})["m"]["w"]).tobytes() == np.asarray(new).tobytes(), label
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


'''
a = 'if __name__ == "__main__":'
assert s.count(a) == 1 and "test_reference_of_another_float_type" not in s
s = s.replace(a, new + a)
b = "test_unchanged_values_are_marked(); test_fast_profile_is_fast_on_small_changes();"
assert s.count(b) == 1; s = s.replace(b, b + " test_reference_of_another_float_type();")
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("test added")
