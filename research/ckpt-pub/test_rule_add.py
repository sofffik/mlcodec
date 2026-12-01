p = "C:/tmp/mlcodec-pkg/tests/test_checkpoint_parts.py"; s = open(p, encoding="utf-8").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:70]); s = s.replace(a, b)
rep('''        predicted = [k for k, e in ent.items() if "pred" in e]
        assert len(predicted) == 1 and "exp_avg_sq" in predicted[0], predicted
        keep = tc._decay_plan; tc._decay_plan = lambda a, b: {}                             # the same save without the prediction
        try: plain, _ = tc.torch_save(q, new, prev=old)
        finally: tc._decay_plan = keep
        assert size < 0.9 * plain, (size, plain)
''', '''        predicted = [k for k, e in ent.items() if "pred" in e and "exp_avg_sq" in k]
        assert len(predicted) == 1, sorted(k for k, e in ent.items() if "pred" in e)
        plain, _ = tc.torch_save(q, new, prev=old, predict=False)                           # the same save without any prediction
        assert not any("pred" in e for e in _footer(q)["tensors"])
        assert size < 0.9 * plain, (size, plain)
''')
new = '''def test_rule_is_found_without_names():
    """Nothing here is called `exp_avg_sq`, and there is no optimizer dict: the rule is read off the data."""
    r = np.random.default_rng(5); n = 300_000
    w0 = (r.standard_normal(n) * 0.02).astype(np.float32); touched = r.random(n) < 0.3
    c = np.float32(1 - 1e-5); w1 = w0.copy()
    for _ in range(10): w1 *= c                                                           # ten steps of weight decay ...
    w1 = np.where(touched, (w1 + r.standard_normal(n).astype(np.float32) * np.float32(1e-4)).astype(np.float32), w1)   # ... plus real updates on 30%
    buf0 = (r.standard_normal(n) * 1e-3).astype(np.float32); buf1 = buf0.copy()
    for _ in range(10): buf1 *= np.float32(0.9)                                            # a momentum buffer under another name
    buf1 = np.where(touched, (buf1 + r.standard_normal(n).astype(np.float32) * np.float32(1e-3)).astype(np.float32), buf1)
    u0 = np.maximum((r.standard_normal(n) ** 2 * 1e-6).astype(np.float32), np.float32(1e-8)); u0[r.random(n) < 0.4] = np.float32(1e-8)
    u1 = u0.copy()
    for _ in range(10): u1 = np.maximum(u1 * np.float32(0.999), np.float32(1e-8))          # Adamax-like: a decay that stops at a floor
    dense0 = (r.standard_normal(n) * 0.02).astype(np.float32); dense1 = (dense0 + r.standard_normal(n).astype(np.float32) * np.float32(1e-4)).astype(np.float32)
    old = {"step": 500, "params": {"a": w0, "dense": dense0}, "slots": {"mom": buf0, "norm": u0}}
    new = {"step": 510, "params": {"a": w1, "dense": dense1}, "slots": {"mom": buf1, "norm": u1}}
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.ckp"); q = os.path.join(d, "b.ckp")
        size, _ = tc.torch_save(p, new, prev=old); plain, _ = tc.torch_save(q, new, prev=old, predict=False)
        ent = {e["id"]: e for e in _footer(p)["tensors"]}; base = {e["id"]: e for e in _footer(q)["tensors"]}
        def of(name): return [k for k in ent if '"%s"' % name in k][0]
        assert ent[of("a")]["pred"]["kind"] == "mul32" and ent[of("a")]["pred"]["steps"] == 10, ent[of("a")].get("pred")
        assert "pred" in ent[of("mom")] and "pred" in ent[of("norm")] and "floor" in ent[of("norm")]["pred"], (ent[of("mom")].get("pred"), ent[of("norm")].get("pred"))
        assert "pred" not in ent[of("dense")]                                              # no rule, no prediction
        for name, limit in (("a", 0.75), ("mom", 0.75), ("norm", 0.3)):
            assert ent[of(name)]["len"] < limit * base[of(name)]["len"], (name, ent[of(name)]["len"], base[of(name)]["len"])
        assert size < 0.8 * plain
        got = tc.torch_load(p, prev=old)
        for grp, name, want in (("params", "a", w1), ("params", "dense", dense1), ("slots", "mom", buf1), ("slots", "norm", u1)):
            assert np.asarray(got[grp][name]).tobytes() == want.tobytes(), name
        old2 = {"params": {"a": w0, "dense": dense0}, "slots": {"mom": buf0, "norm": u0}}   # no step counter anywhere: still predicted
        new2 = {"params": {"a": w1, "dense": dense1}, "slots": {"mom": buf1, "norm": u1}}
        tc.torch_save(p, new2, prev=old2); e2 = {e["id"]: e for e in _footer(p)["tensors"]}
        assert "pred" in e2[[k for k in e2 if '"a"' in k][0]]
        assert np.asarray(tc.torch_load(p, prev=old2)["slots"]["norm"]).tobytes() == u1.tobytes()


'''
a = "def test_prediction_records_are_checked():"
assert a in s and "test_rule_is_found_without_names" not in s
s = s.replace(a, new + a, 1)
rep('''{"scale": (0.5).hex()}, {"kind": ["pow"], "c": (0.5).hex()}):''', '''{"scale": (0.5).hex()}, {"kind": ["pow"], "c": (0.5).hex()},
                {"kind": "pow", "c": (0.5).hex(), "floor": "x"}, {"kind": "pow", "c": (0.5).hex(), "floor": (-1.0).hex()}, {"kind": "pow", "c": (0.5).hex(), "floor": (1e-300).hex()}):''')
rep("test_prediction_records_are_checked(); test_real_torch_optimizer();", "test_rule_is_found_without_names(); test_prediction_records_are_checked(); test_real_torch_optimizer();")
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("tests updated")
