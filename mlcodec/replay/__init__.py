"""Bit-exact optimizer steps for NumPy and PyTorch.

A step stores the gradient and corrections to a deterministic CPU prediction.
Start with a base state, then call load_step in order. TorchStepRecorder and
apply_state are optional PyTorch adapters. See the Replay README for examples.

Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
from ._backend import DecodeError
from ._base import load_base, restore, save_base
from ._native import KINDS, _L, choose_kind, replay, scalars
from ._step import FORMAT, MAGIC, _parse, encode_step, load_step, save_step, step_info
from ._torch import TorchStepRecorder, apply_state

__all__ = [
    "load_base", "restore", "save_base",
    "DecodeError", "KINDS", "FORMAT", "MAGIC", "choose_kind", "replay", "scalars",
    "encode_step", "load_step", "save_step", "step_info", "TorchStepRecorder", "apply_state",
]
