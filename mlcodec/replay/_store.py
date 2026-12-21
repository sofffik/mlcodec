"""Local history index. Branches share immutable payload files and copy only index entries.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
import hashlib
import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from itertools import zip_longest
from pathlib import Path

from ._backend import DecodeError, _MAXBLK
from ._metadata import save_annotation
from ._base import load_base, save_base
from ._step import _write_parts, load_step

_PARALLEL_BYTES = 8 << 20


def _can_overlap(state, threads):
    """Use a spare worker only when the codec cannot already occupy it."""
    workers = threads or os.cpu_count() or 1
    if workers < 2:
        return False
    size = 0
    for parts in state.values():
        if parts["w"].size > (workers - 1) * _MAXBLK:
            return False
        size += sum(a.nbytes for a in parts.values())
    return size >= _PARALLEL_BYTES


def fingerprint(state, step=None, settings=None):
    """Also cover untouched parameters and Adam counters, which aren't in MLRSTEP1."""
    digest = hashlib.sha256(json.dumps([step, settings]).encode())
    for name in sorted(state):
        for key, a in sorted(state[name].items()):
            digest.update(json.dumps([name, key, a.shape, a.dtype.str]).encode())
            digest.update(memoryview(a).cast("B"))
    return digest.digest()


def check_number(n):
    if type(n) is not int or not 0 <= n < 2**63:
        raise ValueError("expected a nonnegative 64-bit step number")
    return n


def tip(db, branch):
    row = db.execute("SELECT step, node FROM history WHERE branch=? ORDER BY step DESC LIMIT 1",
                     (branch,)).fetchone()
    if row is None:
        raise ValueError("unknown branch %r" % branch)
    return tuple(row)


def copy_branch(db, source, target, step):
    if not isinstance(target, str) or not target.strip() or "\0" in target:
        raise ValueError("expected a nonempty branch name")
    if db.execute("SELECT 1 FROM history WHERE branch=? LIMIT 1", (target,)).fetchone():
        raise ValueError("branch %r already exists" % target)
    db.execute("INSERT INTO history SELECT ?,step,node FROM history WHERE branch=? AND step<=?",
               (target, source, step))


class Store:
    def __init__(self, path):
        self.root = Path(path).resolve()
        self.index = self.root / "history.sqlite3"
        self.objects = self.root / "objects"

    @contextmanager
    def transaction(self, write=False):
        if not self.index.is_file():
            raise FileNotFoundError(self.index)
        # Even the first read after a process crash may need SQLite journal recovery.
        mode = "rw" if write or os.access(self.index, os.W_OK) else "ro"
        with closing(sqlite3.connect(self.index.as_uri() + "?mode=" + mode, uri=True)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield db

    def initialize(self, start, interval, layout, state, settings, training=None):
        self.root.mkdir(parents=True, exist_ok=True)
        if any(self.root.iterdir()):
            raise FileExistsError("use an empty directory or Replay.open() for an existing history")
        self.objects.mkdir()
        self.index.touch(exist_ok=False)
        try:
            return self._initialize_index(start, interval, layout, state, settings, training)
        except BaseException:
            # No other operation can create a second history in this directory.
            # Remove only the files reserved for our failed first snapshot.
            self._path(1, True).unlink(missing_ok=True)
            self.index.unlink(missing_ok=True)
            self.objects.rmdir()
            raise

    def _initialize_index(self, start, interval, layout, state, settings, training=None):
        with self.transaction(write=True) as db:
            db.execute("CREATE TABLE config(version INTEGER, start INTEGER, interval INTEGER, layout TEXT)")
            db.execute("INSERT INTO config VALUES (1,?,?,?)", (start, interval, layout))
            db.execute("""CREATE TABLE nodes(
                id INTEGER PRIMARY KEY, parent INTEGER REFERENCES nodes(id),
                base INTEGER NOT NULL, digest BLOB NOT NULL, settings TEXT NOT NULL)""")
            db.execute("""CREATE TABLE history(
                branch TEXT NOT NULL, step INTEGER NOT NULL, node INTEGER REFERENCES nodes(id),
                PRIMARY KEY(branch,step)) WITHOUT ROWID""")
            node, digest = self.append(db, "main", start, None, start, state, settings)
            if training is not None:
                # Readers without PyTorch must also notice a missing annotation.
                db.execute("CREATE TABLE training_config(version INTEGER NOT NULL)")
                db.execute("INSERT INTO training_config VALUES (1)")
            save_annotation(db, node, training=training)
            return node, digest

    def _path(self, node, base):
        return self.objects / ("%016x.%s" % (node, "npz" if base else "mlrs"))

    def append(self, db, branch, step, parent, base, state, settings, encode_delta=None,
               threads=None, timer=None, prepared=None):
        # Only private CPU snapshots cross threads. Finish both operations
        # before creating a file. A queued delta may already be encoding.
        if prepared is not None:
            digest = fingerprint(state, step, settings)
            payload = prepared.result()
        elif base != step and _can_overlap(state, threads):
            with ThreadPoolExecutor(max_workers=1) as pool:
                checksum = pool.submit(fingerprint, state, step, settings)
                payload = encode_delta()
                digest = checksum.result()
        else:
            digest = fingerprint(state, step, settings)
            if base != step:
                payload = encode_delta()
        if timer:
            # Add only the wait and setup outside encode_delta, never count overlap twice.
            timer.mark("checksum_outside_encode")
        # Never reuse a dangling ID after recovery from a damaged index.
        db.execute("CREATE INDEX IF NOT EXISTS replay_history_nodes ON history(node)")
        cur = db.execute("""INSERT INTO nodes(id,parent,base,digest,settings)
                         SELECT max(coalesce((SELECT max(id) FROM nodes),0),
                                    coalesce((SELECT max(node) FROM history),0))+1,?,?,?,?""",
                         (parent, base, digest, settings))
        node = cur.lastrowid
        path = self._path(node, base == step)
        if base == step:
            save_base(path, state, fsync=True)
        else:
            _write_parts(path, payload, fsync=True)
        # The payload must exist before the SQLite commit publishes its index entry.
        if os.name == "posix":
            fd = os.open(self.objects, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        if timer:
            timer.mark("write")
        db.execute("INSERT INTO history VALUES (?,?,?)", (branch, step, node))
        return node, digest

    def _target(self, db, branch, step):
        if step is None:
            step = tip(db, branch)[0]
        check_number(step)
        target = db.execute("""SELECT node, parent, base, digest, settings FROM history
                              JOIN nodes ON node=id WHERE branch=? AND step=?""", (branch, step)).fetchone()
        if target is None:
            first, last = db.execute("SELECT min(step),max(step) FROM history WHERE branch=?", (branch,)).fetchone()
            if first is not None and first <= step <= last:
                raise DecodeError("missing history entry at step %d" % step)
            raise ValueError("step %d is unavailable on branch %r" % (step, branch))
        return step, target

    def _chain(self, db, branch, step, target):
        """Check every index entry, even when another branch shares its files."""
        base = target["base"]
        rows = db.execute("""SELECT step, node, parent, base FROM history JOIN nodes ON node=id
                            WHERE branch=? AND step BETWEEN ? AND ? ORDER BY step""", (branch, base, step))
        previous = None
        expected = base
        for number, node, parent, anchor in rows:
            if number != expected or anchor != base or (number != base and parent != previous):
                raise DecodeError("broken history before step %d" % number)
            yield number, node, number == base
            previous = node
            expected += 1
        if expected != step + 1 or previous != target["node"]:
            raise DecodeError("broken history at step %d" % step)

    def _decode(self, branch, row, state, threads):
        number, node, is_base = row
        path = self._path(node, is_base)
        try:
            return load_base(path) if is_base else load_step(path, state, threads=threads)
        except (DecodeError, FileNotFoundError) as e:
            raise DecodeError("cannot read step %d on %r: %s" % (number, branch, e)) from e

    @staticmethod
    def _checked(state, step, target):
        if fingerprint(state, step, target["settings"]) != target["digest"]:
            raise DecodeError("history checksum mismatch at step %d" % step)
        return (step, target["node"]), state, target["settings"]

    def read(self, db, branch, step, threads):
        """Decode at most one checkpoint interval. Reject holes and broken parent links."""
        step, target = self._target(db, branch, step)
        state = None
        for row in self._chain(db, branch, step, target):
            state = self._decode(branch, row, state, threads)
        return self._checked(state, step, target)

    def read_pair(self, db, left, first, right, second, threads):
        """Decode common ancestors once. load_step never mutates its input."""
        first, a = self._target(db, left, first)
        second, b = self._target(db, right, second)
        rows = self._chain(db, left, first, a)
        others = self._chain(db, right, second, b)
        before = after = None
        for x, y in zip_longest(rows, others):
            if x == y and before is after:
                before = after = self._decode(left, x, before, threads)
            else:
                if x is not None:
                    before = self._decode(left, x, before, threads)
                if y is not None:
                    after = self._decode(right, y, after, threads)
        self._checked(before, first, a)
        if before is not after:
            self._checked(after, second, b)
        return before, after
