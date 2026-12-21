"""Persistent, branchable optimizer history for MLCodec Replay.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
import json
from time import perf_counter
from uuid import uuid4

from ._backend import DecodeError
from ._diff import diff_states
from ._step import _encode_parts
from ._store import Store, check_number, copy_branch, fingerprint, tip
from ._torch import TorchStepRecorder, apply_state


class _RecordTimer:
    """Consecutive intervals on the caller's clock. No extra CUDA barriers."""
    def __init__(self):
        self.ms = {"encode": 0.0}
        self.since = perf_counter()

    def mark(self, name):
        now = perf_counter()
        self.ms[name] = self.ms.get(name, 0.0) + (now - self.since) * 1000
        self.since = now


def _layout(rec):
    """Keep the original shapes since the codec stores flattened parameters."""
    groups = []
    for group, names in zip(rec.opt.param_groups, rec.names):
        params = [(name, list(p.shape)) for name, p in zip(names, group["params"])]
        modes = {k: group.get(k) for k in ("foreach", "fused", "capturable", "amsgrad",
                                          "maximize", "differentiable", "decoupled_weight_decay")}
        # Before torch exposed this flag, the optimizer class determined it.
        if modes["decoupled_weight_decay"] == (type(rec.opt).__name__ == "AdamW"):
            modes["decoupled_weight_decay"] = None
        groups.append((params, modes))
    return json.dumps([type(rec.opt).__name__, groups], separators=(",", ":"))


def _settings(rec):
    keys = ("lr", "betas", "eps", "weight_decay", "momentum", "dampening", "nesterov")
    groups = [{k: g[k] for k in keys if k in g} for g in rec.opt.param_groups]
    if type(rec.opt).__name__ == "Adam" and any(g["weight_decay"] != 0 for g in groups):
        raise ValueError("Replay supports Adam only with zero weight decay")
    try:
        return json.dumps(groups, allow_nan=False, separators=(",", ":"))
    except (ValueError, TypeError) as e:
        raise ValueError("Replay needs finite, numeric optimizer settings (use a scalar learning rate)") from e


class Replay:
    """Create a history with Replay.create(), or reopen one with Replay.open().

    After backward(), call record() in place of optimizer.step(). A restore
    moves the live optimizer but never truncates history. Branch to train from
    an earlier step, or roll back to retain the old tip under a backup name.
    """

    def __init__(self, path, optimizer, names, level, threads):
        self._store = Store(path)
        self.last_record_ms = None
        self._threads = threads
        self._rec = None
        if optimizer is not None:
            self._rec = TorchStepRecorder(optimizer, names, level, threads)
            self._names = [(name, p) for g, group_names in zip(optimizer.param_groups, self._rec.names)
                           for name, p in zip(group_names, g["params"])]
        elif names is not None:
            raise ValueError("names require an optimizer")

    @classmethod
    def create(cls, path, optimizer, names=None, *, start_step=0, checkpoint_interval=100,
               level=1, threads=None):
        """Save the initial state on main in a new or empty directory.

        Every checkpoint_interval updates, write an independent base instead
        of a delta. Zero keeps only the initial base.
        """
        if optimizer is None:
            raise ValueError("creating a history requires an optimizer")
        self = cls(path, optimizer, names, level, threads)
        self._start = check_number(start_step)
        self._interval = check_number(checkpoint_interval)
        self._layout = _layout(self._rec)
        self._name = "main"
        node = self._store.initialize(start_step, checkpoint_interval, self._layout,
                                      self._rec.state(), _settings(self._rec))
        self._cursor = (start_step, node)
        return self

    @classmethod
    def open(cls, path, optimizer=None, names=None, *, branch="main", level=1, threads=None):
        """Reopen a branch, applying its tip to the optional live optimizer."""
        self = cls(path, optimizer, names, level, threads)
        with self._store.transaction() as db:
            config = db.execute("SELECT version,start,interval,layout FROM config").fetchone()
            if config is None or config["version"] != 1:
                raise DecodeError("unsupported Replay history version")
            _, self._start, self._interval, self._layout = config
            self._name = branch
            self._cursor = tip(db, branch)
            if self._rec is not None:
                self._check_layout()
                self._select(branch, self._store.read(db, branch, None, threads))
        return self

    @property
    def name(self):
        """Active branch name."""
        return self._name

    @property
    def step(self):
        """Currently selected step, which may precede the branch tip."""
        return self._cursor[0]

    @property
    def head(self):
        """Latest committed step on this branch."""
        with self._store.transaction() as db:
            return tip(db, self.name)[0]

    def branches(self):
        """Map each branch name, including rollback backups, to its latest step."""
        with self._store.transaction() as db:
            return dict(db.execute("SELECT branch,max(step) FROM history GROUP BY branch"))

    def _check_layout(self):
        rec = self._rec
        if rec._layout() != rec._params or _layout(rec) != self._layout:
            raise ValueError("optimizer, parameter groups, names, shapes or modes differ from this history")

    def _apply(self, state, settings):
        rec = self._rec
        self._check_layout()
        groups = json.loads(settings)
        if len(groups) != len(rec.opt.param_groups):
            raise DecodeError("inconsistent optimizer group count")
        for saved in groups:
            if "betas" in saved:
                saved["betas"] = tuple(saved["betas"])
        # Restore group options as well, including when a failed step changed them.
        previous = [dict(g) for g in rec.opt.param_groups]
        try:
            for group, saved in zip(rec.opt.param_groups, groups):
                group.update(saved)
            apply_state(rec.opt, state, self._names)
        except BaseException:
            for group, original in zip(rec.opt.param_groups, previous):
                group.clear()
                group.update(original)
            raise
        rec.opt.zero_grad(set_to_none=True)

    def _select(self, name, entry):
        cursor, state, settings = entry
        if self._rec is not None:
            self._apply(state, settings)
        self._name, self._cursor = name, cursor
        return state

    def record(self, *, profile=False):
        """Run exactly one optimizer update, commit it, and return its step number.

        Refuse stale writers and unrecorded changes before updating the optimizer.
        If the update or publication fails, restore the pre-step tensors.
        With profile=True, expose wall-clock phases in last_record_ms on success.
        Any new attempt clears the previous timing report.
        """
        self.last_record_ms = None
        timer = _RecordTimer() if profile else None
        rec = self._rec
        if rec is None:
            raise RuntimeError("open the history with an optimizer to record updates")
        self._check_layout()
        settings = _settings(rec)
        number = check_number(self.step + 1)
        updated = False
        try:
            with self._store.transaction(write=True) as db:
                if tip(db, self.name) != self._cursor:
                    raise RuntimeError("not at the current tip: restore(), branch() or rollback() first")
                parent = self._cursor[1]
                row = db.execute("SELECT base,digest,settings FROM nodes WHERE id=?", (parent,)).fetchone()
                if timer:
                    timer.mark("preflight")
                prev, grads, meta = rec._capture(full=True)
                if timer:
                    timer.mark("capture")
                if not grads:
                    raise RuntimeError("record() needs gradients: call backward() first")
                if fingerprint(prev, self.step, row["settings"]) != row["digest"]:
                    raise RuntimeError("unrecorded tensor changes: restore() before recording")
                if timer:
                    timer.mark("verify")
                updated = True
                rec.opt.step()
                new = rec.state()
                if timer:
                    timer.mark("update_snapshot")
                groups = rec._groups(prev, grads, meta, new)
                # A hook modifying inactive parameters cannot be encoded by a gradient-only step.
                if any(fingerprint({k: prev[k]}) != fingerprint({k: new[k]}) for k in prev if k not in grads):
                    raise RuntimeError("an optimizer hook changed a parameter without a gradient")

                def encode_delta():
                    if timer:
                        timer.mark("checksum_outside_encode")
                    payload = _encode_parts(rec.kind, groups, prev, grads, new, rec.level, rec.threads)
                    if timer:
                        timer.mark("encode")
                    return payload

                base = row["base"]
                if self._interval and (number - self._start) % self._interval == 0:
                    base = number
                new_settings = _settings(rec)
                if timer:
                    timer.mark("prepare")
                node = self._store.append(db, self.name, number, parent, base, new, new_settings,
                                          encode_delta, rec.threads, timer)
        except BaseException:
            if updated:
                self._apply(prev, settings)
            raise
        self._cursor = (number, node)
        if timer:
            timer.mark("commit")
            self.last_record_ms = dict(timer.ms, total=sum(timer.ms.values()))
        return number

    def restore(self, step=None):
        """Select a step (default tip), apply it if bound, and return its NumPy state."""
        with self._store.transaction() as db:
            entry = self._store.read(db, self.name, step, self._threads)
        return self._select(self.name, entry)

    def diff(self, first, second, *, other_branch=None):
        """Compare two recorded states without touching the live optimizer or cursor."""
        with self._store.transaction() as db:
            branch = self.name if other_branch is None else other_branch
            a, b = self._store.read_pair(db, self.name, check_number(first),
                                         branch, check_number(second), self._threads)
        return diff_states(a, b)

    def checkout(self, name):
        """Switch to an existing branch at its latest step."""
        with self._store.transaction() as db:
            entry = self._store.read(db, name, None, self._threads)
        return self._select(name, entry)

    def branch(self, step=None, name=None):
        """Create and select a branch at step (default cursor). Return its name."""
        if name is None:
            name = "branch-" + uuid4().hex[:12]
        if self._rec is not None:
            self._check_layout()
        with self._store.transaction(write=True) as db:
            entry = self._store.read(db, self.name, self.step if step is None else step, self._threads)
            if step is None and entry[0] != self._cursor:
                raise RuntimeError("the selected step has been replaced: restore() first")
            copy_branch(db, self.name, name, entry[0][0])
        self._select(name, entry)
        return name

    def rollback(self, step=None):
        """Move this branch back to step, or back one update. Return the old tip's backup branch."""
        if self._rec is not None:
            self._check_layout()
        with self._store.transaction(write=True) as db:
            head, node = tip(db, self.name)
            if (head, node) != self._cursor:
                raise RuntimeError("restore the current tip before rolling back")
            target = head - 1 if step is None else check_number(step)
            if not self._start <= target < head:
                raise ValueError("rollback needs an earlier recorded step")
            entry = self._store.read(db, self.name, target, self._threads)
            backup = "backup-%d-%s" % (head, uuid4().hex[:12])
            copy_branch(db, self.name, backup, head)
            db.execute("DELETE FROM history WHERE branch=? AND step>?", (self.name, target))
        self._select(self.name, entry)
        return backup
