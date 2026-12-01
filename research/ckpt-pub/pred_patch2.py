"""Prediction rules found from the data itself, with no knowledge of the optimizer: if a good part of the values that
changed between two checkpoints were all multiplied by one number, that number (as one multiplication, or as K float32
steps, or as K fused steps) is offered as a prediction for the tensor."""
p = "C:/tmp/mlcodec-pkg/mlcodec/torch_ckpt.py"; s = open(p, encoding="utf-8").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:70]); s = s.replace(a, b)

rep('''def _check_pred(pred, tid="?"):''', '''def _step_gap(obj, prev):
    """How many optimizer steps lie between two checkpoints, when they say so: the most common positive difference of
    the per-parameter `step` entries of optimizer states, else of a top-level step counter. None when unknown."""
    gaps = {}

    def num(x):
        try:
            return int(_as_numpy(x)[0].reshape(-1)[0]) if _is_tensor(x) else int(x)
        except Exception:
            return None

    def add(a, b):
        a, b = num(a), num(b)
        if a is not None and b is not None and 0 < a - b <= 1000000:
            gaps[a - b] = gaps.get(a - b, 0) + 1

    def walk(v, p, depth):
        if isinstance(v, dict) and isinstance(p, dict):
            if isinstance(v.get("state"), dict) and isinstance(p.get("state"), dict):
                for pid, st in v["state"].items():
                    pst = p["state"].get(pid)
                    if isinstance(st, dict) and isinstance(pst, dict) and "step" in st and "step" in pst:
                        add(st["step"], pst["step"])
            for key, val in v.items():
                if isinstance(val, (dict, list, tuple)) and depth < 4:
                    walk(val, p.get(key), depth + 1)
        elif isinstance(v, (list, tuple)) and isinstance(p, (list, tuple)):
            for i, x in enumerate(v[:8]):
                if i < len(p) and depth < 4:
                    walk(x, p[i], depth + 1)

    walk(obj, prev, 0)
    if not gaps and isinstance(obj, dict) and isinstance(prev, dict):
        for name in ("step", "global_step", "steps", "iteration", "iter", "num_updates", "update"):
            if name in obj and name in prev and not isinstance(obj[name], (dict, list, tuple)):
                add(obj[name], prev[name])
    return max(gaps, key=lambda g: (gaps[g], -g)) if gaps else None


_RULE_MIN = 65536                        # tensors smaller than this are not searched for a rule


def _find_rule(a, ref, gap):
    """Candidate predictions read off the data. Looks at a sample of the values that changed: when at least 5% of the
    sample was multiplied by (nearly) one number below 1, returns that number as a one-multiplication prediction and,
    for the step gap when it is known (else one step), the float32 multiplier and the fused-form weight that reproduce
    most sampled values bit for bit. Empty list when no such number stands out."""
    n = a.size
    if n < _RULE_MIN:
        return []
    step = max(1, n // 8192)
    av = np.ascontiguousarray(a.reshape(-1)[::step])
    rv = np.ascontiguousarray(ref.reshape(-1)[::step])
    au, ru = av.view(np.uint32), rv.view(np.uint32)
    ch = (au != ru) & ((ru & 0x7FFFFFFF) != 0) & ((au & 0x7FFFFFFF) != 0)
    need = max(64, av.size // 20)
    if int(ch.sum()) < need:
        return []
    with np.errstate(all="ignore"):
        q = av[ch].astype(np.float64) / rv[ch].astype(np.float64)
    q = q[np.isfinite(q) & (q > 0.0) & (q < 1.0)]
    if q.size < need:
        return []
    q.sort()
    k = gap if gap else 1
    width = max(1e-5, 1.5e-7 * k)        # K roundings spread the ratio by about K units in the last place
    hi = np.searchsorted(q, q * (1.0 + width), side="right")
    cnt = hi - np.arange(q.size)
    i = int(cnt.argmax())
    if int(cnt[i]) < need:
        return []
    r = float(np.median(q[i:hi[i]]))
    if not 0.0 < r < 1.0:
        return []
    cands = [{"kind": "pow", "c": r.hex()}]
    sa, sr = av[ch][:2048], rv[ch][:2048]
    sb = sa.view(np.uint32)

    def exact(cand):
        return int((_predict(sr, cand).view(np.uint32) == sb).sum())

    def around(x):
        x = np.float32(x)
        out = [x]
        lo = hi_ = x
        for _ in range(2):
            lo = np.nextafter(lo, np.float32(0.0)); hi_ = np.nextafter(hi_, np.float32(2.0))
            out += [lo, hi_]
        return [float(v) for v in out if 0.0 < float(v) < 1.0]

    root = r ** (1.0 / k)
    for kind, limit, centre in (("mul32", _REPLAY_MUL, root), ("fma", _REPLAY_FMA, 1.0 - root)):
        if k > limit:
            continue
        best, hits = None, 0
        for c in around(centre):
            cand = {"kind": kind, "c": c.hex(), "steps": k}
            h = exact(cand)
            if h > hits:
                best, hits = cand, h
        if best is not None and hits * 20 >= sb.size:
            cands.append(best)
    return cands


def _check_pred(pred, tid="?"):''')

rep('''def torch_save(path, obj, prev=None, threads=None, level=0, fsync=False, allow_pickle=False):''',
    '''def torch_save(path, obj, prev=None, threads=None, level=0, fsync=False, allow_pickle=False, predict=True):''')
rep('''    With prev=, an optimizer's running averages (Adam/AdamW `exp_avg`, `exp_avg_sq`, RMSprop `square_avg`) are coded
    against a prediction made from the earlier values whenever a sample says that is cheaper; the prediction used is
    recorded with the tensor, so loading needs nothing but the same earlier checkpoint.
''', '''    With prev=, a float32 tensor is coded against a prediction made from its earlier values whenever a sample says
    that is cheaper than the earlier values themselves. Predictions come from two places: the optimizer's own rule
    where the state is recognised (Adam/AdamW `exp_avg`, `exp_avg_sq`, RMSprop `square_avg`), and a rule read off the
    data for any tensor (weights under weight decay, momentum buffers, other optimizers and libraries): "most values
    that changed were multiplied by this number". The prediction used is recorded with the tensor, so loading needs
    nothing but the same earlier checkpoint. predict=False codes against the earlier values only.
''')
rep('''    decay = _decay_plan(obj, prev) if prev is not None else {}
''', '''    decay = _decay_plan(obj, prev) if prev is not None and predict else {}
    gap = _step_gap(obj, prev) if prev is not None and predict else None
''')
rep('''                cands = decay.get(k)
                if cands and job[2] is not None and m["dtype"] == "float32":
''', '''                cands = list(decay.get(k) or ())
                if predict and job[2] is not None and m["dtype"] == "float32":
                    cands += [c for c in _find_rule(job[0], job[2], gap) if c not in cands]
                if cands and job[2] is not None and m["dtype"] == "float32":
''')
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")
