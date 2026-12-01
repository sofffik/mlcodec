"""Prediction records get an optional floor: predicted values are not allowed below it. Adamax keeps max(beta2 * u, eps),
so values sitting on eps stay there; without the floor a multiplication spoils that unchanged half and the prediction
is (rightly) rejected."""
p = "C:/tmp/mlcodec-pkg/mlcodec/torch_ckpt.py"; s = open(p, encoding="utf-8").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:70]); s = s.replace(a, b)

rep('''    limit = {"pow": 1, "mul32": _REPLAY_MUL, "fma": _REPLAY_FMA}.get(kind) if isinstance(kind, str) else None
    if limit is None or not 0.0 < c < 1.0 or not 1 <= steps <= limit:
        raise ValueError("tensor %s has an invalid prediction record" % tid)
    return kind, c, steps
''', '''    limit = {"pow": 1, "mul32": _REPLAY_MUL, "fma": _REPLAY_FMA}.get(kind) if isinstance(kind, str) else None
    if limit is None or not 0.0 < c < 1.0 or not 1 <= steps <= limit:
        raise ValueError("tensor %s has an invalid prediction record" % tid)
    if "floor" in pred:
        try:
            floor = float.fromhex(pred["floor"])
        except (TypeError, ValueError, AttributeError) as e:
            raise ValueError("tensor %s has an unreadable prediction record" % tid) from e
        if not 0.0 < floor < 3.0e38 or float(np.float32(floor)) != floor:
            raise ValueError("tensor %s has an invalid prediction record" % tid)
    return kind, c, steps
''')
rep('''            out[i:i + chunk] = y
    return out.reshape(ref.shape)
''', '''            out[i:i + chunk] = y
    if "floor" in pred:                                # the rule is max(decayed value, floor)
        np.maximum(out, np.float32(float.fromhex(pred["floor"])), out=out)
    return out.reshape(ref.shape)
''')
rep('''    cands = [{"kind": "pow", "c": r.hex()}]
    sa, sr = av[ch][:2048], rv[ch][:2048]
''', '''    extra = {}
    lo = float(min(av.min(), rv.min()))                # a floor: the smallest value is positive, shared by both checkpoints and common
    if 0.0 < lo < 3.0e38 and int((av == np.float32(lo)).sum()) >= need and int((rv == np.float32(lo)).sum()) >= need:
        extra = {"floor": lo.hex()}
    cands = [dict({"kind": "pow", "c": r.hex()}, **extra)]
    sa, sr = av[ch][:2048], rv[ch][:2048]
''')
rep('''            cand = {"kind": kind, "c": c.hex(), "steps": k}
''', '''            cand = dict({"kind": kind, "c": c.hex(), "steps": k}, **extra)
''')
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")
