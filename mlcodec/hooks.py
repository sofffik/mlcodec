"""Framework hook adapters that write mlcodec files from native save/load callbacks.

These are duck-typed hooks: they do not import ``pytorch_lightning`` or
``transformers`` at module import time, and they do not replace the frameworks'
own checkpoint writers. They add an mlcodec copy alongside whatever the trainer
already saves.

    from mlcodec.hooks import LightningMLCodecCallback, HuggingFaceMLCodecCallback

    trainer.callbacks.append(LightningMLCodecCallback("step.fdls"))

    class CodecTrainer(Trainer):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.add_callback(HuggingFaceMLCodecCallback())

FSDP helpers materialise a full state dict on rank 0 with the official
``FSDP.state_dict_type`` context before passing it to the ordinary codec.
``save_resharded_state`` / ``load_resharded_state`` go further and use the
official ``torch.distributed.checkpoint.state_dict`` API, which produces
canonical fully qualified names for model and optimizer state and can reshard
across parallelism configurations. ``save_deepspeed_resharded_model`` uses
DeepSpeed's own ZeRO-to-FP32 converter. None of these replace a framework
trainer or invent a private resharding format; they only write the gathered
state with mlcodec.

Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md).
"""
import dataclasses
import os
from collections.abc import Mapping

from . import integrations, torch_ckpt


class LightningMLCodecCallback:
    """Write each Lightning checkpoint dict as an mlcodec file from a callback.

    ``on_save_checkpoint`` writes ``checkpoint`` to ``path``, or to the path
    returned by ``path_fn(trainer, pl_module, checkpoint)`` when supplied; it
    does not modify the dict that Lightning will save itself. A second save is
    delta-coded against the first, using an in-memory clone, so no old file is
    read. With ``restore=True`` the reference and path used by the most recent
    save are kept separately for ``on_load_checkpoint``, which merges the
    compressed copy back into the dict Lightning supplies. Memory held between
    saves: one copy of the checkpoint, two with ``restore=True``. With
    ``ref_dir=`` (a directory on a local disk) the copies are raw scratch files
    there, memory-mapped, and nothing of the checkpoint's size stays in memory.

    Set ``allow_pickle=True`` only for trusted checkpoints: real Lightning dicts
    often contain callback/scheduler objects that JSON cannot represent.
    """

    def __init__(self, path=None, path_fn=None, prev=None, threads=None, level=0,
                 fsync=False, allow_pickle=False, restore=False, map_location=None, ref_dir=None, ref_coded=False):
        if path is None and path_fn is None:
            raise ValueError("LightningMLCodecCallback needs path or path_fn")
        # ref_dir: keep the reference(s) as raw scratch files in that local directory, memory-mapped, not in memory
        # ref_coded: keep them CODED instead - in memory (the coded size, not a full copy) or, with ref_dir, in one
        # coded scratch file; each tensor is decoded again only when the next save needs it as a reference
        if ref_coded:
            self._disk = [torch_ckpt._CodedRef(ref_dir, threads=threads, level=level) for _ in range(2)]
        else:
            self._disk = [torch_ckpt._DiskRef(ref_dir), torch_ckpt._DiskRef(ref_dir)] if ref_dir is not None else None
        self.path = os.fspath(path) if path is not None else None
        self.path_fn = path_fn
        self.prev = prev
        self.last_prev = None
        self.last_path = self.path
        self.threads = threads
        self.level = level
        self.fsync = fsync
        self.allow_pickle = allow_pickle
        self.restore = restore
        self.map_location = map_location
        self.last_result = None

    def _path(self, trainer, pl_module, checkpoint):
        if self.path_fn is None:
            return self.path
        out = self.path_fn(trainer, pl_module, checkpoint)
        if out is None:
            raise ValueError("LightningMLCodecCallback path_fn returned None")
        return os.fspath(out)

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        if not isinstance(checkpoint, Mapping):
            raise TypeError("LightningMLCodecCallback expects a checkpoint mapping")
        out = self._path(trainer, pl_module, checkpoint)
        parent = os.path.dirname(os.path.abspath(out))
        if parent:
            os.makedirs(parent, exist_ok=True)
        ref = self.prev
        self.last_path = out
        self.last_result = torch_ckpt.torch_save(
            out, checkpoint, prev=ref, threads=self.threads,
            level=self.level, fsync=self.fsync, allow_pickle=self.allow_pickle)
        # The reference of the file just written is needed again only to read that file back (restore=True).
        # Without restore it is released before the new copy is taken: one copy held, never two.
        self.last_prev = ref if self.restore else None
        self._ref_released = ref is not None and not self.restore
        self.prev = ref = None
        if self._disk is None:
            self.prev = torch_ckpt._clone(checkpoint)
        else:
            if self.restore:                     # the file that holds the reference of this save is kept; the other one is rewritten
                self._disk.reverse()
            self.prev = self._disk[0].store(checkpoint)
        return self.last_result

    def close(self):
        """Drop the references; with ref_dir, remove the scratch files."""
        self.prev = self.last_prev = None
        for d in self._disk or ():
            d.close()

    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        if not self.restore:
            return checkpoint
        if getattr(self, "_ref_released", False):
            raise ValueError("LightningMLCodecCallback: restore=True must be set before the checkpoint is saved; "
                             "without it the reference of the last save is released to save memory")
        loaded = torch_ckpt.torch_load(
            self.last_path, prev=self.last_prev, allow_pickle=self.allow_pickle,
            map_location=self.map_location)
        if isinstance(checkpoint, dict):
            checkpoint.update(loaded)
            return checkpoint
        return loaded


class HuggingFaceMLCodecCallback:
    """Save ``model.state_dict()`` to an mlcodec file from a Trainer callback.

    ``on_save`` uses ``path_fn(args, state)`` when supplied, then an explicit
    ``path``, then ``args.output_dir/checkpoint-<step>/filename`` (or
    ``args.output_dir/filename`` when no global step is available). ``base`` is
    an optional state dict or path used for delta coding. With
    ``update_base=True`` (the default), each saved state becomes the reference
    for the next save; set it to ``False`` to keep one fixed base.
    The callback does not replace ``Trainer.save_model`` and does not save the
    model config, tokenizer or optimizer state.
    """

    def __init__(self, path=None, path_fn=None, filename="model.fdls", base=None,
                 threads=None, level=0, allow_pickle=False, update_base=True):
        self.path = os.fspath(path) if path is not None else None
        self.path_fn = path_fn
        self.last_path = self.path
        self.filename = filename
        self.base = base
        self.update_base = update_base
        self.threads = threads
        self.level = level
        self.allow_pickle = allow_pickle
        self.last_result = None

    def _output(self, args, state=None):
        if self.path_fn is not None:
            out = self.path_fn(args, state)
            if out is None:
                raise ValueError("HuggingFaceMLCodecCallback path_fn returned None")
            return os.fspath(out)
        if self.path is not None:
            return self.path
        output_dir = getattr(args, "output_dir", None) or os.getcwd()
        step = getattr(state, "global_step", None)
        if step is not None:
            return os.path.join(os.fspath(output_dir), "checkpoint-%s" % step, self.filename)
        return os.path.join(os.fspath(output_dir), self.filename)

    def on_save(self, args, state, control, model=None, **kwargs):
        if model is None:
            model = kwargs.get("model")
        if model is None or not hasattr(model, "state_dict"):
            raise ValueError("HuggingFaceMLCodecCallback.on_save needs model=...")
        out = self._output(args, state)
        self.last_path = out
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        state_dict = model.state_dict()
        self.last_result = torch_ckpt.torch_save(
            out, state_dict, prev=integrations._prev(self.base, self.allow_pickle),
            threads=self.threads, level=self.level, allow_pickle=self.allow_pickle)
        if self.update_base:
            self.base = None                     # release the old base first: never two copies at once
            self.base = torch_ckpt._clone(state_dict)
        return self.last_result

    def load_model(self, model, path=None, base=None, map_location="cpu", strict=True):
        """Restore a state dict saved by this callback into ``model``."""
        return integrations.load_pretrained(
            model, path or self.last_path or self._output(None),
            base=self.base if base is None else base,
            map_location=map_location, strict=strict, allow_pickle=self.allow_pickle)


def _fsdp_api():
    try:
        import torch
        from torch.distributed.fsdp import (FullyShardedDataParallel as FSDP,
                                            FullStateDictConfig, StateDictType)
    except ImportError as e:
        raise ImportError("FSDP helpers require torch.distributed.fsdp") from e
    return torch, FSDP, StateDictType, FullStateDictConfig


def save_fsdp_model(model, path, base=None, rank0_only=True, threads=None,
                    level=0, allow_pickle=False):
    """Materialise a full FSDP state dict on rank 0 and write it as mlcodec.

    Returns ``(0, 0)`` on non-zero ranks when ``rank0_only=True``; otherwise
    returns ``(file_bytes, raw_tensor_bytes)``. All ranks must call this.
    """
    torch, FSDP, StateDictType, FullStateDictConfig = _fsdp_api()
    cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=rank0_only)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, cfg):
        state = model.state_dict()
    if (rank0_only and torch.distributed.is_available()
            and torch.distributed.is_initialized() and torch.distributed.get_rank() != 0):
        return (0, 0)
    return torch_ckpt.torch_save(
        os.fspath(path), state, prev=integrations._prev(base, allow_pickle),
        threads=threads, level=level, allow_pickle=allow_pickle)


def load_fsdp_model(model, path, prev=None, map_location="cpu", strict=True,
                    allow_pickle=False, rank0_only=False):
    """Load a full-state mlcodec file into an FSDP-wrapped model.

    ``rank0_only=False`` is the default for loading because every rank needs the
    full state dict to call ``load_state_dict``. Set it to ``True`` only if your
    wrapper handles broadcasting from rank 0.
    """
    _, FSDP, StateDictType, FullStateDictConfig = _fsdp_api()
    state = integrations._as_torch_tree(torch_ckpt.torch_load(
        os.fspath(path), prev=integrations._prev(prev, allow_pickle),
        map_location=map_location, allow_pickle=allow_pickle), map_location)
    cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=rank0_only)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, cfg):
        model.load_state_dict(state, strict=strict)
    return model


def _dcp_state_dict_api():
    """Import the official reshardable state-dict API lazily."""
    try:
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions, get_state_dict, set_state_dict)
    except ImportError as e:
        raise ImportError(
            "resharded state helpers need torch.distributed.checkpoint.state_dict "
            "(PyTorch 2.2+); upgrade torch or use save_fsdp_model instead") from e
    return StateDictOptions, get_state_dict, set_state_dict


def _dcp_options(StateDictOptions, full_state_dict=True, cpu_offload=True,
                 strict=True, broadcast_from_rank0=False):
    """Build StateDictOptions without passing fields unknown to this torch build."""
    wanted = {
        "full_state_dict": full_state_dict,
        "cpu_offload": cpu_offload,
        "strict": strict,
        "broadcast_from_rank0": broadcast_from_rank0,
    }
    known = {f.name for f in dataclasses.fields(StateDictOptions)}
    return StateDictOptions(**{k: v for k, v in wanted.items() if k in known})


def _distributed_rank():
    """Return the process-group rank, or None when no group is active."""
    try:
        import torch
    except ImportError:
        return None
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return None
    return torch.distributed.get_rank()


def _scalarise_optim_state(value):
    """DCP wants optimizer scalars as Python values, not 0-D tensors.

    A 0-D tensor read back from an mlcodec file is a valid state leaf, but
    ``set_state_dict`` promotes it to a 1-D tensor; that changes Adam's ``step``
    shape. Converting only scalar optimizer leaves to Python numbers preserves
    the original state. Model buffers are deliberately not passed through here.
    """
    import numpy as np
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().item() if value.ndim == 0 else value
    if isinstance(value, np.ndarray):
        return value.item() if value.ndim == 0 else value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _scalarise_optim_state(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_scalarise_optim_state(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_scalarise_optim_state(v) for v in value)
    return value


def save_resharded_state(model, optimizers, path, base=None, threads=None,
                         level=0, allow_pickle=False, full_state_dict=True,
                         cpu_offload=True):
    """Write model and optimizer state through PyTorch's reshardable DCP API.

    ``get_state_dict`` returns canonical fully qualified names and, with
    ``full_state_dict=True``, gathers sharded tensors from FSDP/DDP/TP onto CPU.
    The result is saved as ``{"model": ..., "optimizer": ...}`` by
    :func:`mlcodec.torch_save`, so delta coding works as usual; coded payloads
    carry the codec's per-block checksum, raw payloads a footer digest. All ranks must call this; with ``full_state_dict=True`` and CPU
    offload, only rank 0 writes the file and other ranks return ``(0, 0)``.
    With ``cpu_offload=False`` every rank receives a full copy, so every rank
    writes; point them at separate paths or use the default offload.

    Returns ``(file_bytes, raw_tensor_bytes)``.
    """
    StateDictOptions, get_state_dict, _ = _dcp_state_dict_api()
    options = _dcp_options(StateDictOptions, full_state_dict=full_state_dict,
                           cpu_offload=cpu_offload)
    model_state, optim_state = get_state_dict(model, optimizers, options=options)
    if full_state_dict and cpu_offload and _distributed_rank() not in (None, 0):
        return (0, 0)
    return torch_ckpt.torch_save(
        os.fspath(path), {"model": model_state, "optimizer": optim_state},
        prev=integrations._prev(base, allow_pickle), threads=threads, level=level,
        allow_pickle=allow_pickle)


def load_resharded_state(model, optimizers, path, prev=None, map_location="cpu",
                         strict=True, allow_pickle=False, full_state_dict=True,
                         cpu_offload=True, broadcast_from_rank0=False):
    """Restore a file written by :func:`save_resharded_state`.

    ``set_state_dict`` redistributes the gathered tensors into the local model
    and optimizer shards, so the number of ranks or the parallel strategy may
    differ from the writer. It is normally called on every rank. Returns the
    ``missing_keys, unexpected_keys`` result from ``set_state_dict``.

    ``broadcast_from_rank0`` is forwarded only when this torch build supports
    it; it requires ``full_state_dict=True``. Every rank still reads the file:
    DCP decides which rank supplies the tensors, and an empty mapping on a
    non-zero rank would make ``set_state_dict`` treat the call as optimizer-only.
    """
    StateDictOptions, _, set_state_dict = _dcp_state_dict_api()
    options = _dcp_options(StateDictOptions, full_state_dict=full_state_dict,
                           cpu_offload=cpu_offload, strict=strict,
                           broadcast_from_rank0=broadcast_from_rank0)
    loaded = integrations._as_torch_tree(torch_ckpt.torch_load(
        os.fspath(path), prev=integrations._prev(prev, allow_pickle),
        map_location=map_location, allow_pickle=allow_pickle), map_location)
    if not isinstance(loaded, Mapping) or "model" not in loaded or "optimizer" not in loaded:
        raise ValueError("resharded checkpoint needs {'model': ..., 'optimizer': ...}")
    return set_state_dict(
        model, optimizers,
        model_state_dict=loaded["model"],
        optim_state_dict=_scalarise_optim_state(loaded["optimizer"]),
        options=options)


def _deepspeed_zero_to_fp32_api():
    """Import DeepSpeed's official ZeRO consolidation helper lazily."""
    try:
        from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
    except ImportError as e:
        raise ImportError(
            "save_deepspeed_resharded_model needs DeepSpeed; install it in the "
            "training environment or use the generic directory adapter") from e
    return get_fp32_state_dict_from_zero_checkpoint


def save_deepspeed_resharded_model(checkpoint_dir, path, tag=None,
                                   exclude_frozen_parameters=False, base=None,
                                   threads=None, level=0, allow_pickle=False):
    """Recover ZeRO sharded FP32 master weights and write them as mlcodec.

    DeepSpeed stores FP32 master weights inside ``*_optim_states.pt`` shards.
    Its official ``get_fp32_state_dict_from_zero_checkpoint`` consolidates
    ZeRO-1/2/3 shards into a plain state dict; this helper only codes that
    result. It does **not** save the original optimizer moments, scheduler or
    DeepSpeed metadata, and the recovered values are the FP32 master weights
    rather than a bit-identical copy of the shards.

    ``checkpoint_dir`` is the directory containing ``latest`` and the tag
    folder, not the tag folder itself. Returns ``(file_bytes, raw_tensor_bytes)``.
    """
    converter = _deepspeed_zero_to_fp32_api()
    state = converter(os.fspath(checkpoint_dir), tag=tag,
                      exclude_frozen_parameters=exclude_frozen_parameters)
    return torch_ckpt.torch_save(
        os.fspath(path), state, prev=integrations._prev(base, allow_pickle),
        threads=threads, level=level, allow_pickle=allow_pickle)


def load_deepspeed_resharded_model(model, path, prev=None, map_location="cpu",
                                   strict=True, allow_pickle=False):
    """Load a model state written by :func:`save_deepspeed_resharded_model`.

    The result is a normal model state dict, so the target model does not need
    DeepSpeed installed. Optimizer state is not restored.
    """
    state = integrations._as_torch_tree(torch_ckpt.torch_load(
        os.fspath(path), prev=integrations._prev(prev, allow_pickle),
        map_location=map_location, allow_pickle=allow_pickle), map_location)
    return model.load_state_dict(state, strict=strict)
