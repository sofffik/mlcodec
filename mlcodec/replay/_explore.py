"""Compare real training continuations from one verified history entry.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from itertools import islice
import math
from numbers import Real
import random
from typing import NamedTuple, Tuple
from uuid import uuid4

import numpy as np

from ._store import check_number, copy_branch
from ._torch import _same_state


class Trial(NamedTuple):
    """One recorded candidate, scored at the end of the horizon."""
    lr: float
    branch: str
    score: float


class Exploration(NamedTuple):
    """Candidates in input order, with the first best finite result selected."""
    trials: Tuple[Trial, ...]
    best: Trial

    @property
    def best_lr(self):
        return self.best.lr

    @property
    def best_branch(self):
        return self.best.branch

    @property
    def best_score(self):
        return self.best.score


def _number(x, label):
    import torch
    if isinstance(x, (np.ndarray, torch.Tensor)) and x.ndim == 0:
        x = x.item()
    if isinstance(x, bool) or not isinstance(x, Real):
        raise ValueError("%s must be a real scalar" % label)
    try:
        return float(x)
    except OverflowError as exc:
        raise ValueError("%s is out of range" % label) from exc


def _random_state(devices):
    """Capture the default generators used by typical training callbacks."""
    import torch
    py, numpy, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
    cuda = {d: torch.cuda.get_rng_state(d) for d in devices}

    def reset():
        random.setstate(py)
        np.random.set_state(numpy)
        torch.set_rng_state(cpu)
        for device, state in cuda.items():
            torch.cuda.set_rng_state(state, device)
    return reset


def _common_evaluation(devices):
    """Use the first trial's post-training RNG state for every evaluation."""
    reset = None

    def begin():
        nonlocal reset
        if reset is None:
            reset = _random_state(devices)
        else:
            reset()
    return begin


@contextmanager
def _isolate(run):
    """Temporarily give each trial private optimizer state, retaining caller objects."""
    import torch
    opt = run._rec.opt
    groups, state = opt.param_groups, opt.state
    # The caller may have pending gradients and settings changed since the last
    # commit. Checking out its branch again would destroy that live state.
    live = [(p, p.detach().to("cpu", copy=True), p.grad) for _, p in run._names]

    def reset_optimizer():
        opt.param_groups = [dict(group, params=list(group["params"])) for group in groups]
        opt.state = defaultdict(dict)

    try:
        yield reset_optimizer
    finally:
        opt.param_groups, opt.state = groups, state
        with torch.no_grad():
            for p, value, grad in live:
                p.copy_(value)
                p.grad = grad


def _forbid_step(*args):
    raise RuntimeError("explore() owns optimizer.step(). Only compute gradients in train_step")


def _train(worker, lr, horizon, train_step, evaluate, batches, reset_eval):
    import torch
    opt = worker._rec.opt
    for group in opt.param_groups:
        group["lr"] = lr
    for i in range(horizon):
        opt.zero_grad(set_to_none=True)
        number = worker.step + 1
        with torch.enable_grad(), opt.register_step_pre_hook(_forbid_step):
            if batches is None:
                train_step(number)
            else:
                train_step(number, deepcopy(batches[i]))
        if any(group["lr"] != lr for group in opt.param_groups):
            raise RuntimeError("train_step must not change the candidate learning rate")
        worker.record()
        if any(group["lr"] != lr for group in opt.param_groups):
            raise RuntimeError("optimizer changed the candidate learning rate")
    opt.zero_grad(set_to_none=True)
    reset_eval()
    with torch.no_grad(), opt.register_step_pre_hook(_forbid_step):
        score = _number(evaluate(), "evaluation score")
    # A score must describe the state checkout() can actually retrieve.
    worker._check_layout()
    with worker._store.transaction() as db:
        final = worker._cached_parent(worker._parent(db))
    if not _same_state(final, worker._rec._snapshot(copy=False)):
        raise RuntimeError("evaluate() changed weights or optimizer state")
    return Trial(lr, worker.name, score)


def explore(run, step, learning_rates, horizon, train_step, evaluate, mode, batches):
    if run._rec is None:
        raise RuntimeError("open the history with an optimizer to explore")
    run._check_layout()
    check_number(step)
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    check_number(step + horizon)
    if mode not in ("min", "max"):
        raise ValueError("mode must be 'min' or 'max'")
    if not callable(train_step) or not callable(evaluate):
        raise TypeError("train_step and evaluate must be callable")
    devices = {p.device for _, p in run._names if p.is_cuda}
    restore_rng = _random_state(devices)
    try:
        rates = tuple(_number(lr, "learning rate") for lr in learning_rates)
        if not rates or any(not math.isfinite(lr) or lr < 0 for lr in rates):
            raise ValueError("provide at least one finite nonnegative learning rate")
        if len(set(rates)) != len(rates):
            raise ValueError("learning rates must be distinct")
        if batches is not None:
            # An iterator may repeatedly yield the same mutable buffer.
            batches = tuple(deepcopy(batch) for batch in islice(batches, horizon))
            if len(batches) != horizon:
                raise ValueError("batches must supply at least horizon items")

        prefix = "explore-%d-%s" % (step, uuid4().hex[:12])
        names = ["%s-%d-lr%s" % (prefix, i, lr) for i, lr in enumerate(rates, 1)]
        # Read the shared prefix once. Pin all forks to the same node before
        # invoking user code. No training callback holds a SQLite transaction.
        with run._store.transaction(write=True) as db:
            anchor = run._store.read(db, run.name, step, run._threads)
            if step == run.step and anchor[0] != run._cursor:
                raise RuntimeError("the selected step was replaced: restore() first")
            for name in names:
                copy_branch(db, run.name, name, step)

        reset_train = _random_state(devices)
        reset_eval = _common_evaluation(devices)
        trials = []
        with _isolate(run) as reset_optimizer:
            for name, rate in zip(names, rates):
                reset_optimizer()
                worker = type(run)(run._store.root, run._rec.opt, run._names,
                                   run._rec.level, run._threads)
                worker._layout, worker._start, worker._interval = run._layout, run._start, run._interval
                worker._select(name, anchor)
                reset_train()
                trials.append(_train(worker, rate, horizon, train_step, evaluate, batches, reset_eval))
                del worker
        valid = [t for t in trials if math.isfinite(t.score)]
        if not valid:
            raise ValueError("no finite evaluation scores in the recorded branches")
        choose = min if mode == "min" else max
        return Exploration(tuple(trials), choose(valid, key=lambda t: t.score))
    finally:
        restore_rng()
