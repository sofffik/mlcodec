"""Read-only visual projection of a Replay index. No tensor values are embedded.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
import json
import math

from ._metadata import has_table
from ._recovery import _scan
from ._view import PAGE


def _numbers(raw):
    try:
        return {key: val for key, val in json.loads(raw or "{}").items()
                if type(val) in (float, int) and math.isfinite(val)}
    except (TypeError, ValueError, AttributeError, OverflowError):
        return {}


def snapshot(run, verify=False):
    """Summarize each shared object once. Verification and index use the same read transaction."""
    optimizer, groups = json.loads(run._layout)
    parameters = sum(math.prod(shape) for names, _ in groups for _, shape in names)
    branches, nodes, trials = [], {}, []
    with run._store.transaction() as db:
        names = [r[0] for r in db.execute(
            "SELECT DISTINCT branch FROM history ORDER BY branch!='main',branch")]
        annotated = has_table(db, "annotations")
        fields = "a.metrics,a.training IS NOT NULL,a.update_settings" if annotated else "NULL,0,NULL"
        join = "LEFT JOIN annotations a ON a.node=h.node" if annotated else ""
        query = """SELECT h.step,h.node,n.base,n.settings,%s FROM history h
                   LEFT JOIN nodes n ON n.id=h.node %s WHERE branch=? ORDER BY step""" % (fields, join)
        endpoints = {}
        for name in names:
            steps, errors = [], {}
            if verify:
                errors = {step: reason for step, _, reason in _scan(run, db, name) if reason is not None}
            for step, node, base, settings, metrics, context, used in db.execute(query, (name,)):
                if node not in nodes:
                    try:
                        size = run._store._path(node, base == step).stat().st_size
                    except FileNotFoundError:
                        size = None
                    try:
                        lr = json.loads(used or settings)[0].get("lr")
                        if type(lr) not in (int, float) or not math.isfinite(lr):
                            lr = None
                    except (AttributeError, KeyError, IndexError, TypeError, ValueError, OverflowError):
                        lr = None
                    nodes[node] = dict(base=step == base, size=size, lr=lr,
                                       metrics=_numbers(metrics), context=bool(context))
                steps.append([step, node])
                # Prefer the trial's own branch over a later fork inheriting its endpoint.
                if node not in endpoints or name.startswith(("optimize-", "explore-")):
                    endpoints[node] = (name, step)
            branches.append(dict(name=name, steps=steps, errors=errors))
        if has_table(db, "trials"):
            for node, study, params, score, mode, horizon in db.execute(
                    "SELECT node,study,params,score,mode,horizon FROM trials ORDER BY node DESC"):
                if node in endpoints:
                    name, step = endpoints[node]
                    if score is not None and not math.isfinite(score):
                        score = None
                    trials.append(dict(branch=name, step=step, study=study, score=score, mode=mode,
                                       params=json.loads(params), horizon=horizon))
        size = sum(n["size"] or 0 for n in nodes.values()) + run._store.index.stat().st_size
    return dict(active=run.name, cursor=run.step, optimizer=optimizer, parameters=parameters,
                branches=branches, nodes=nodes, trials=trials, size=size, verified=verify)


def render(run, verify=False, live=False):
    info = snapshot(run, verify=verify)
    # Keep user-defined names out of HTML parsing, including closing script tags.
    payload = json.dumps(info, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    return PAGE.replace("/*LIVE*/false", "true" if live else "false").replace("/*SNAPSHOT*/null", payload)
