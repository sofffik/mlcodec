"""pytest tests/  (or: python tests/test_checkpoint_parts.py)

Two things a real training checkpoint has that plain weights do not:
  - exact zeros and 16-bit-valued numbers mixed into 32-bit tensors (untouched embedding rows, frozen parts);
  - optimizer second moments, which decay by a known factor per step.
"""
import json, os, struct, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mlcodec
from mlcodec import torch_ckpt as tc


def _rt(a, level=0, threads=1):
    c = mlcodec.compress(a, threads=threads, level=level)
    b = mlcodec.decompress(c, a.dtype, a.shape, threads=threads)
    assert np.asarray(b).tobytes() == a.tobytes()
    return len(c) / a.nbytes


def test_zeros_and_mixed_widths():
    r = np.random.default_rng(3); n = 600_003; row = 512; rows = (n + row - 1) // row
    f = (r.standard_normal(n) * 0.02).astype(np.float32)
    h = (r.standard_normal(n) * 0.02).astype(np.float16).astype(np.float32)        # float32 numbers that are exactly 16-bit
    b = ((r.standard_normal(n) * 0.02).astype(np.float32).view(np.uint32) & 0xFFFF0000).view(np.float32)   # bfloat16 kept in float32
    def rowmask(p): return np.repeat(r.random(rows) < p, row)[:n]
    plain = _rt(f)
    for level in (0, 1):
        z = f.copy(); z[rowmask(0.3)] = 0; assert _rt(z, level) < 0.75 * plain             # zero rows cost next to nothing
        s = f.copy(); s[r.random(n) < 0.5] = 0; assert _rt(s, level) < 0.62 * plain        # scattered zeros: about one bit each
        m = np.where(rowmask(0.4), h, f); assert _rt(m, level) < 0.88 * plain              # half of the rows are 16-bit numbers
        m2 = np.where(rowmask(0.4), b, f); assert _rt(m2, level) < 0.88 * plain
        both = m.copy(); both[rowmask(0.2)] = 0; assert _rt(both, level) < 0.75 * plain
        _rt(np.zeros(5000, np.float32), level); _rt(np.where(r.random(5000) < 0.99, 0, f[:5000]).astype(np.float32), level)
        z16 = f.astype(np.float16); z16[rowmask(0.3)[:n]] = 0; assert _rt(z16, level) < 0.8 * _rt(f.astype(np.float16), level)
        neg = f.copy(); neg[::3] = -0.0; _rt(neg, level)                                   # minus zero is not a zero to drop
    for nn in (255, 256, 257, 1000, (1 << 20) + 7):                                        # sizes around the switch-on point and a block edge
        x = np.where(np.arange(nn) % 3 == 0, 0, np.resize(f, nn)).astype(np.float32); _rt(x); _rt(x, threads=3)
        y = np.where(np.arange(nn) % 2 == 0, np.resize(h, nn), np.resize(f, nn)).astype(np.float32); _rt(y)


def test_low_halves_from_a_dictionary():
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


def _adam_state(step, m, v):
    return {"state": {0: {"step": step, "exp_avg": m, "exp_avg_sq": v}}, "param_groups": [{"lr": 1e-4, "betas": [0.9, 0.999], "eps": 1e-8, "params": [0]}]}


def _footer(path):
    data = open(path, "rb").read(); n = struct.unpack("<Q", data[-8:])[0]
    return json.loads(data[-8 - n:-8])


def test_second_moments_are_predicted():
    r = np.random.default_rng(4); n = 400_000; K = 20
    v0 = (r.standard_normal(n) ** 2 * 1e-6).astype(np.float32); m0 = (r.standard_normal(n) * 1e-3).astype(np.float32)
    g2 = np.where(r.random(n) < 0.2, r.standard_normal(n) ** 2 * 1e-6, 0.0)                # most entries saw no gradient in these K steps
    v1 = (v0.astype(np.float64) * 0.999 ** K + (1 - 0.999 ** K) * g2).astype(np.float32)
    old = {"model": {"w": m0}, "optimizer": _adam_state(100, m0, v0)}
    new = {"model": {"w": m0}, "optimizer": _adam_state(100 + K, (m0 * np.float32(0.5)).astype(np.float32), v1)}
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.ckp"); q = os.path.join(d, "b.ckp")
        size, _ = tc.torch_save(p, new, prev=old)
        got = tc.torch_load(p, prev=old)
        assert got["optimizer"]["state"][0]["exp_avg_sq"].tobytes() == v1.tobytes() and got["optimizer"]["state"][0]["step"] == 100 + K
        ent = {e["id"]: e for e in _footer(p)["tensors"]}
        predicted = [k for k, e in ent.items() if "pred" in e and "exp_avg_sq" in k]
        assert len(predicted) == 1, sorted(k for k, e in ent.items() if "pred" in e)
        plain, _ = tc.torch_save(q, new, prev=old, predict=False)                           # the same save without any prediction
        assert not any("pred" in e for e in _footer(q)["tensors"])
        assert size < 0.9 * plain, (size, plain)
        assert ent[predicted[0]]["pred"]["kind"] in ("pow", "mul32"), ent[predicted[0]]["pred"]
        wrong = {"model": {"w": m0}, "optimizer": _adam_state(100, m0, (v0 * np.float32(1.01)).astype(np.float32))}
        try: tc.torch_load(p, prev=wrong); raise AssertionError("a wrong earlier checkpoint was accepted")
        except ValueError: pass
        # when the moments did not decay (a dense, steady gradient), the plain reference must be kept
        flat = {"model": {"w": m0}, "optimizer": _adam_state(100 + K, m0, (v0 * (1 + 1e-4 * r.standard_normal(n))).astype(np.float32))}
        tc.torch_save(q, flat, prev=old)
        assert not any("pred" in e for e in _footer(q)["tensors"])
        assert tc.torch_load(q, prev=old)["optimizer"]["state"][0]["exp_avg_sq"].tobytes() == flat["optimizer"]["state"][0]["exp_avg_sq"].tobytes()


def test_real_torch_optimizer():
    try:
        import torch
    except ImportError:
        print("torch not installed: skipped"); return
    torch.manual_seed(0)
    emb = torch.nn.Embedding(4000, 64); lin = torch.nn.Linear(64, 16)
    opt = torch.optim.AdamW(list(emb.parameters()) + list(lin.parameters()), lr=1e-3)
    def steps(k):
        for _ in range(k):
            ids = torch.randint(0, 400, (32,))                                             # only a tenth of the rows is ever used
            loss = lin(emb(ids)).pow(2).mean(); loss.backward(); opt.step(); opt.zero_grad()
    steps(200); old = {"model": {k: v.clone() for k, v in emb.state_dict().items()}, "optimizer": opt.state_dict()}
    import copy; old = copy.deepcopy(old)
    steps(10); new = {"model": {k: v.clone() for k, v in emb.state_dict().items()}, "optimizer": copy.deepcopy(opt.state_dict())}
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.ckp"); tc.torch_save(p, new, prev=old)
        got = tc.torch_load(p, prev=old)
        for pid in new["optimizer"]["state"]:
            for name in ("exp_avg", "exp_avg_sq"):
                assert np.asarray(got["optimizer"]["state"][pid][name]).tobytes() == new["optimizer"]["state"][pid][name].numpy().tobytes()
        kinds = {e["id"]: e["pred"]["kind"] for e in _footer(p)["tensors"] if "pred" in e}
        emb_v = [k for k in kinds if "exp_avg_sq" in k and '["i",0]' in k.replace(" ", "")]
        assert emb_v and kinds[emb_v[0]] == "mul32", kinds     # untouched embedding rows are reproduced exactly by replaying the optimizer's multiplications
        print("predictions chosen:", sorted(kinds.items()))
    print("real torch optimizer: second moments predicted and restored exactly")


def test_rule_is_found_without_names():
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


def test_library_prediction_equals_numpy():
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


def test_prediction_records_are_checked():
    ref = (np.random.default_rng(1).standard_normal(1000) * 1e-3).astype(np.float32)
    for bad in ({"kind": "mul32", "c": (0.999).hex(), "steps": 10 ** 9}, {"kind": "pow", "c": (1.5).hex()}, {"kind": "exec", "c": (0.5).hex()},
                {"kind": "fma", "c": "zz", "steps": 1}, {"kind": "mul32", "c": (0.5).hex(), "steps": 0}, {"scale": (0.5).hex()}, {"kind": ["pow"], "c": (0.5).hex()},
                {"kind": "pow", "c": (0.5).hex(), "floor": "x"}, {"kind": "pow", "c": (0.5).hex(), "floor": (-1.0).hex()}, {"kind": "pow", "c": (0.5).hex(), "floor": (1e-300).hex()}):
        try: tc._predict(ref, bad); raise AssertionError("accepted %r" % (bad,))
        except ValueError: pass
    a = tc._predict(ref, {"kind": "mul32", "c": float(np.float32(0.999)).hex(), "steps": 3}); b = ref * np.float32(0.999) * np.float32(0.999) * np.float32(0.999)
    assert a.tobytes() == b.astype(np.float32).tobytes()
    big = np.resize(ref, 200_001); one = tc._predict(big, {"kind": "fma", "c": float(np.float32(0.1)).hex(), "steps": 5})
    assert one[:1000].tobytes() == tc._predict(ref, {"kind": "fma", "c": float(np.float32(0.1)).hex(), "steps": 5}).tobytes()   # chunking does not change values



def test_group_step():
    """DeepSpeed keeps the step count in param_groups, not in each parameter's state: the gap is still found."""
    from mlcodec import torch_ckpt as tc
    r = np.random.default_rng(3); v = np.abs(r.standard_normal(70000)).astype(np.float32)
    def st(step, vv):
        return {"optimizer": {"state": {0: {"exp_avg_sq": vv}}, "param_groups": [{"betas": (0.9, 0.95), "step": step, "params": [0]}]}}
    old, new = st(100, v), st(109, (v * np.float32(0.95) ** 9).astype(np.float32))
    assert tc._step_gap(new, old) == 9
    plan = tc._decay_plan(new, old)
    assert any(c.get("steps") == 9 for cs in plan.values() for c in cs), plan

if __name__ == "__main__":
    test_group_step()
    test_zeros_and_mixed_widths(); test_low_halves_from_a_dictionary(); test_second_moments_are_predicted(); test_rule_is_found_without_names(); test_library_prediction_equals_numpy(); test_prediction_records_are_checked(); test_real_torch_optimizer(); print("checkpoint-part tests passed")
