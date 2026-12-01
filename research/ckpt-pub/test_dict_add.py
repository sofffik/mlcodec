p = "C:/tmp/mlcodec-pkg/tests/test_checkpoint_parts.py"; s = open(p, encoding="utf-8").read()
new = '''def test_low_halves_from_a_dictionary():
    """Weights that started as 16-bit numbers and only went through weight decay (rows the training never touched):
    their low 16 bits take a handful of values. Also data with few distinct values at all."""
    r = np.random.default_rng(7); n = 700_003; row = 512; rows = (n + row - 1) // row
    f = (r.standard_normal(n) * 0.02).astype(np.float32)
    d = (r.standard_normal(n) * 0.02).astype(np.float16).astype(np.float32); c = np.float32(1 - 1e-7)
    for _ in range(300): d *= c                                                            # 300 optimizer steps of weight decay, as float32 does them
    assert not (d.astype(np.float16).astype(np.float32) == d).all()                        # no longer 16-bit numbers
    mask = np.repeat(r.random(rows) < 0.45, row)[:n]
    plain = _rt(f)
    for level in (0, 1):
        assert _rt(d, level) < 0.62 * plain                                                # every value of that kind
        assert _rt(np.where(mask, d, f), level) < 0.86 * plain                             # 45% of the rows
        z = np.where(mask, d, f); z[np.repeat(r.random(rows) < 0.2, row)[:n]] = 0; _rt(z, level)   # under a zero wrapper
        five = np.array([0x0000, 0x1234, 0x8000, 0xE450, 0xFFFF], np.uint32)
        assert _rt(((f.view(np.uint32) & 0xFFFF0000) | five[r.integers(0, 5, n)]).view(np.float32), level) < 0.6 * plain
        many = r.integers(0, 65536, 1000).astype(np.uint32)                                # more values than the dictionary holds
        _rt(((f.view(np.uint32) & 0xFFFF0000) | many[(r.random(n) ** 3 * 1000).astype(np.int64)]).view(np.float32), level)
        q = (np.clip(np.round(f / np.float32(0.0005)), -127, 127).astype(np.int8).astype(np.float32) * np.float32(0.000517)).astype(np.float32)
        assert _rt(q, level) < 0.7 * plain                                                 # 8-bit weights multiplied back by a scale
    for nn in (255, 256, 257, 1000, 16383, 16385, (1 << 20) + 5):
        x = np.resize(np.where(mask, d, f), nn).astype(np.float32); _rt(x); _rt(x, threads=3)
    assert abs(_rt(f) - plain) < 1e-12                                                     # plain data is not touched


'''
a = "def _adam_state(step, m, v):"
assert a in s and "test_low_halves_from_a_dictionary" not in s
s = s.replace(a, new + a, 1)
b = "test_zeros_and_mixed_widths(); test_second_moments_are_predicted();"
assert b in s; s = s.replace(b, "test_zeros_and_mixed_widths(); test_low_halves_from_a_dictionary(); test_second_moments_are_predicted();", 1)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("test added")
