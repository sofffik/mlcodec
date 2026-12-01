p = "C:/tmp/mlcodec-pkg/mlcodec/torch_ckpt.py"; s = open(p, encoding="utf-8").read()
def rep(old, new):
    global s
    assert s.count(old) == 1, old[:80]
    s = s.replace(old, new)
rep('''                    for pid in g.get("params", []) or []:
                        st, pst = v["state"].get(pid), p["state"].get(pid)
                        if not isinstance(st, dict) or not isinstance(pst, dict) or "step" not in st or "step" not in pst:
                            continue
                        a, b = num(st["step"]), num(pst["step"])''',
'''                    pg = _group_of(p, g)
                    for pid in g.get("params", []) or []:
                        st, pst = v["state"].get(pid), p["state"].get(pid)
                        if not isinstance(st, dict) or not isinstance(pst, dict):
                            continue
                        # the step count of each parameter, or of its group (DeepSpeed keeps it in param_groups)
                        sa = st["step"] if "step" in st else g.get("step")
                        sb = pst["step"] if "step" in pst else (pg.get("step") if isinstance(pg, dict) else None)
                        if sa is None or sb is None:
                            continue
                        a, b = num(sa), num(sb)''')
rep('''            if isinstance(v.get("state"), dict) and isinstance(p.get("state"), dict):
                for pid, st in v["state"].items():
                    pst = p["state"].get(pid)
                    if isinstance(st, dict) and isinstance(pst, dict) and "step" in st and "step" in pst:
                        add(st["step"], pst["step"])''',
'''            if isinstance(v.get("state"), dict) and isinstance(p.get("state"), dict):
                for pid, st in v["state"].items():
                    pst = p["state"].get(pid)
                    if isinstance(st, dict) and isinstance(pst, dict) and "step" in st and "step" in pst:
                        add(st["step"], pst["step"])
                if isinstance(v.get("param_groups"), (list, tuple)) and isinstance(p.get("param_groups"), (list, tuple)):
                    for g, pg in zip(v["param_groups"], p["param_groups"]):        # DeepSpeed: the step count of a group
                        if isinstance(g, dict) and isinstance(pg, dict) and "step" in g and "step" in pg:
                            add(g["step"], pg["step"])''')
rep('''def _decay_plan(obj, prev):''', '''def _group_of(p, g):
    """the param group of the earlier optimizer state p that holds the same parameters as group g, or None"""
    try:
        want = list(g.get("params", []) or [])
        for pg in p.get("param_groups", []) or []:
            if isinstance(pg, dict) and list(pg.get("params", []) or []) == want:
                return pg
    except Exception:
        pass
    return None


def _decay_plan(obj, prev):''')
open(p, "w", encoding="utf-8", newline="\n").write(s)

p = "C:/tmp/mlcodec-pkg/tests/test_checkpoint_parts.py"; t = open(p, encoding="utf-8").read()
add = '''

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
'''
marker = '\nif __name__ == "__main__":'
assert t.count(marker) == 1, "no main guard"
i = t.index(marker); t = t[:i] + add + t[i:]
j = t.index(marker); k = t.index("\n", j + 1)
t = t[:k + 1] + "    test_group_step()\n" + t[k + 1:]
open(p, "w", encoding="utf-8", newline="\n").write(t)
print("ok")
