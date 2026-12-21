"""Optional per-node metadata. Existing optimizer-only histories need no migration.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
import hashlib
import json
import math
from collections.abc import Mapping
from numbers import Real
from typing import NamedTuple, Optional

from ._backend import DecodeError


class Annotation(NamedTuple):
    metrics: Optional[str] = None
    training: Optional[bytes] = None
    update_settings: Optional[str] = None


def prepare_metrics(metrics, after_step):
    if after_step is not None and not callable(after_step):
        raise TypeError("after_step must be callable")
    if metrics is None:
        return None
    if not isinstance(metrics, Mapping):
        raise TypeError("metrics must be a mapping")
    result = {}
    for key, value in metrics.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("metric names must be non-empty strings")
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError("metrics must be finite scalar numbers")
        result[key] = float(value)
    return json.dumps(result, separators=(",", ":"), allow_nan=False)


def _digest(node, fields):
    h = hashlib.sha256(str(node).encode())
    for value in fields:
        data = value.encode() if isinstance(value, str) else value
        h.update((-1 if data is None else len(data)).to_bytes(8, "big", signed=True))
        if data is not None:
            h.update(data)
    return h.digest()


def save_annotation(db, node, metrics=None, training=None, update_settings=None):
    fields = Annotation(metrics, training, update_settings)
    if fields == Annotation():
        return
    db.execute("""CREATE TABLE IF NOT EXISTS annotations(
        node INTEGER PRIMARY KEY REFERENCES nodes(id), metrics TEXT,
        training BLOB, update_settings TEXT, digest BLOB NOT NULL)""")
    db.execute("INSERT INTO annotations VALUES(?,?,?,?,?)", (node, *fields, _digest(node, fields)))


def has_table(db, name):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def annotation(db, node):
    if has_table(db, "annotations"):
        row = db.execute("SELECT metrics,training,update_settings,digest FROM annotations WHERE node=?",
                         (node,)).fetchone()
        if row is not None:
            fields = Annotation(*row[:3])
            if (any(v is not None and not isinstance(v, t) for v, t in zip(fields, (str, bytes, str)))
                    or _digest(node, fields) != row[3]):
                raise DecodeError("invalid Replay metadata for node %s" % node)
            return fields
    return Annotation()
