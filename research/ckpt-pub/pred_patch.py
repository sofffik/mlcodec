p = "C:/tmp/mlcodec-pkg/mlcodec/torch_ckpt.py"; s = open(p, encoding="utf-8").read()
i = s.index("def _decay_plan(obj, prev):"); j = s.index("def torch_save(path, obj, prev=None")
new = '''_REPLAY_MUL, _REPLAY_FMA = 256, 64        # most optimizer steps replayed one by one, per kind


def _decay_plan(obj, prev):
    """An optimizer's running averages change in a known way where the gradient was zero: `exp_avg_sq` (RMSprop:
    `square_avg`) is multiplied by beta2 (alpha) every step, `exp_avg` moves towards zero by 1 - beta1 of itself.
    Looks for optimizer state dicts ({"state": {...}, "param_groups": [...]}) present in both obj and prev and returns
    {tensor key: [candidate predictions]}, each candidate a dict that goes into the footer as it is:
      {"kind": "mul32", "c": hex of the float32 factor, "steps": K}   K float32 multiplications, as the optimizer does them
      {"kind": "fma",   "c": hex of float32(1 - beta1), "steps": K}   K times x - c * x with one rounding (fused form)
      {"kind": "pow",   "c": hex of the float64 factor ** K}          one multiplication, for long gaps"""
    out = {}

    def num(x):
        try:
            return int(_as_numpy(x)[0].reshape(-1)[0]) if _is_tensor(x) else int(x)
        except Exception:
            return None

    def walk(v, p, path):
        if isinstance(v, dict):
            if (isinstance(v.get("state"), dict) and isinstance(v.get("param_groups"), (list, tuple))
                    and isinstance(p, dict) and isinstance(p.get("state"), dict)):
                for g in v["param_groups"]:
                    if not isinstance(g, dict):
                        continue
                    betas = g.get("betas") if isinstance(g.get("betas"), (list, tuple)) and len(g["betas"]) > 1 else (None, None)
                    bases = (("exp_avg_sq", betas[1], False), ("square_avg", g.get("alpha"), False), ("exp_avg", betas[0], True))
                    for pid in g.get("params", []) or []:
                        st, pst = v["state"].get(pid), p["state"].get(pid)
                        if not isinstance(st, dict) or not isinstance(pst, dict) or "step" not in st or "step" not in pst:
                            continue
                        a, b = num(st["step"]), num(pst["step"])
                        if a is None or b is None or not 0 < a - b <= 1000000:
                            continue
                        K = a - b
                        for name, base, first in bases:
                            if base is None or name not in st or name not in pst:
                                continue
                            try:
                                base = float(base)
                            except (TypeError, ValueError):
                                continue
                            if not 0.0 < base < 1.0:
                                continue
                            cands = []
                            if 0.0 < base ** K < 1.0:
                                cands.append({"kind": "pow", "c": (base ** K).hex()})
                            c32 = float(np.float32(base))
                            if K <= _REPLAY_MUL and 0.0 < c32 < 1.0:
                                cands.append({"kind": "mul32", "c": c32.hex(), "steps": K})
                            w32 = float(np.float32(1.0 - base))
                            if first and K <= _REPLAY_FMA and 0.0 < w32 < 1.0:
                                cands.append({"kind": "fma", "c": w32.hex(), "steps": K})
                            if cands:
                                out[_key(path + ("state", pid, name))] = cands
            for key, val in v.items():
                if isinstance(key, (str, int)):
                    walk(val, p.get(key) if isinstance(p, dict) else None, path + (key,))
        elif isinstance(v, (list, tuple)):
            for i, x in enumerate(v):
                walk(x, p[i] if isinstance(p, (list, tuple)) and i < len(p) else None, path + (i,))

    walk(obj, prev, ())
    return out


def _check_pred(pred, tid="?"):
    """Validates a prediction record read from a file; returns (kind, c, steps)."""
    try:
        kind = pred["kind"]
        c = float.fromhex(pred["c"])
        steps = int(pred.get("steps", 1))
    except (TypeError, KeyError, ValueError, AttributeError) as e:
        raise ValueError("tensor %s has an unreadable prediction record" % tid) from e
    limit = {"pow": 1, "mul32": _REPLAY_MUL, "fma": _REPLAY_FMA}.get(kind) if isinstance(kind, str) else None
    if limit is None or not 0.0 < c < 1.0 or not 1 <= steps <= limit:
        raise ValueError("tensor %s has an invalid prediction record" % tid)
    return kind, c, steps


def _predict(ref, pred):
    """The reference a prediction record stands for. Only IEEE multiplications, subtractions and float64 -> float32
    roundings on values taken from the record, so every machine gets the same bits."""
    kind, c, steps = _check_pred(pred)
    r = np.ascontiguousarray(ref).reshape(-1)
    out = np.empty(r.size, np.float32)
    chunk = 1 << 16                                    # a chunk stays in the cache while its steps are replayed
    c32 = np.float32(c)
    for i in range(0, r.size, chunk):
        x = r[i:i + chunk]
        if kind == "pow":
            out[i:i + chunk] = (x.astype(np.float64) * c).astype(np.float32)
        elif kind == "mul32":
            o = out[i:i + chunk]
            np.multiply(x, c32, out=o)
            for _ in range(steps - 1):
                np.multiply(o, c32, out=o)
        else:
            y = x.astype(np.float64)
            for _ in range(steps):
                y -= c * y
                y = y.astype(np.float32).astype(np.float64)
            out[i:i + chunk] = y
    return out.reshape(ref.shape)


def _choose_pred(a, ref, cands):
    """The candidate whose prediction is cheapest on a sample of `a`, or None when the plain reference is as good.
    A one-pass prediction is preferred unless replaying the steps is clearly better."""
    step = max(1, a.size // 32768)
    av = np.ascontiguousarray(a.reshape(-1)[::step])
    rv = np.ascontiguousarray(ref.reshape(-1)[::step])

    def ints(x):
        u = x.view(np.uint32).astype(np.int64)
        return np.where(u >> 31, -(u & 0x7FFFFFFF) - 1, u)

    ai = ints(av)

    def cost(x):
        return float(np.log2(np.abs(ai - ints(x)) + 1.0).sum())

    best, best_cost = None, 0.98 * cost(rv)
    for cand in cands:                                  # "pow" comes first
        c = cost(_predict(rv, cand))
        if c < (best_cost if best is None else 0.95 * best_cost):
            best, best_cost = cand, c
    return best


'''
s = s[:i] + new + s[j:]
a = '''                factor = decay.get(k)
                if factor is not None and job[2] is not None and m["dtype"] == "float32":
                    pred = _scaled(job[2], factor)
                    if _closer(job[0], pred, job[2]):
                        m["pred"] = {"scale": float(factor).hex()}
                        job = (job[0], job[1], pred)
'''
b = '''                cands = decay.get(k)
                if cands and job[2] is not None and m["dtype"] == "float32":
                    pred = _choose_pred(job[0], job[2], cands)
                    if pred is not None:
                        m["pred"] = pred
                        job = (job[0], job[1], _predict(job[2], pred))
'''
assert a in s; s = s.replace(a, b)
a = '''    if pred is not None:                                # the reference is the earlier tensor times a recorded factor
        try:
            factor = float.fromhex(pred["scale"])
        except (TypeError, KeyError, ValueError) as e:
            raise ValueError("tensor %s has an unreadable prediction record" % m["id"]) from e
        if m["dtype"] != "float32" or not 0.0 < factor <= 1.0:
            raise ValueError("tensor %s has an invalid prediction record" % m["id"])
        r = _scaled(r, factor)
'''
b = '''    if pred is not None:                                # the reference is a recorded prediction made from the earlier tensor
        _check_pred(pred, m["id"])
        if m["dtype"] != "float32":
            raise ValueError("tensor %s has an invalid prediction record" % m["id"])
        r = _predict(r, pred)
'''
assert a in s; s = s.replace(a, b)
a = '''    With prev=, an optimizer's second moments are coded against their predicted decay instead of the earlier values
    whenever a sample says that is cheaper; the factor used is recorded with the tensor.
'''
b = '''    With prev=, an optimizer's running averages (Adam/AdamW `exp_avg`, `exp_avg_sq`, RMSprop `square_avg`) are coded
    against a prediction made from the earlier values whenever a sample says that is cheaper; the prediction used is
    recorded with the tensor, so loading needs nothing but the same earlier checkpoint.
'''
assert a in s; s = s.replace(a, b)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")
