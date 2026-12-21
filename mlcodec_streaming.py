"""Experimental layer-by-layer switching for independent nn.Sequential stages.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0.
Commercial use requires a written licence (LICENSE.md).
"""
from contextlib import contextmanager
import threading

import torch
from torch import nn

if __package__:
    from .mlcodec_versions import VersionError, VersionStore
else:
    from mlcodec_versions import VersionError, VersionStore

__all__ = ["LayerStreamer"]


class LayerStreamer:
    """Own an eval-mode Sequential and switch later stages alongside earlier computation.

    Register complete state dicts on the construction stream. Call with
    (version_name, input) for inference. None selects the original weights.
    """

    def __init__(self, model):
        if type(model) is not nn.Sequential:
            raise VersionError("expected a plain torch.nn.Sequential")
        if any(m.training for m in model.modules()):
            raise VersionError("call model.eval() before constructing LayerStreamer")
        if model._forward_hooks or model._forward_pre_hooks:
            raise VersionError("outer Sequential hooks cannot run during layer streaming")
        if model._parameters or model._buffers:
            raise VersionError("put all parameters and buffers inside the stages")

        # Validate before any VersionStore replaces parameter storage. A view can
        # share an allocation with a different Parameter even if their IDs differ.
        seen, devices = set(), set()
        for items in (model.named_parameters, model.named_buffers):
            for key, tensor in items(remove_duplicate=False):
                if tensor.device.type not in ("cpu", "cuda") or tensor.layout != torch.strided:
                    raise VersionError("expected dense CPU or CUDA tensors")
                devices.add(tensor.device)
                ptr = (tensor.device, tensor.untyped_storage().data_ptr())
                if tensor.numel() and ptr in seen:
                    raise VersionError(f"shared parameter or buffer storage at {key}")
                seen.add(ptr)
        if len(devices) != 1:
            raise VersionError("all stages must share one CPU or CUDA device")
        self.device = devices.pop()
        self._layers = tuple(model._modules.items())
        weighted = {}
        for prefix, layer in self._layers:
            params = dict(layer.named_parameters())
            if params:
                if not any(p.numel() and p.dtype in (torch.float16, torch.bfloat16)
                           for p in params.values()):
                    raise VersionError(f"stage {prefix} needs an FP16 or BF16 parameter")
                weighted[prefix] = layer
        if not weighted:
            raise VersionError("no weighted stages")
        self._owner = self._updates = None
        if self.device.type == "cuda":
            self._owner = torch.cuda.current_stream(self.device)
            self._updates = torch.cuda.Stream(device=self.device)
            for t in (*model.parameters(), *model.buffers()):
                t.record_stream(self._owner)
        self._stores = {key: VersionStore(layer) for key, layer in weighted.items()}
        self._model = model
        self._names = set()
        self._lock = threading.Lock()
        self._failed = False
        self.current = None

    @contextmanager
    def _operation(self):
        if not self._lock.acquire(blocking=False):
            raise VersionError("LayerStreamer is busy")
        try:
            if self._failed:
                raise VersionError("switch failed, rebuild LayerStreamer with a fresh base")
            if any(layer.training for _, layer in self._layers):
                raise VersionError("all stages must remain in eval mode")
            if self._owner is None:
                yield None
                return
            stream = torch.cuda.current_stream(self.device)
            if stream != self._owner:
                stream.wait_stream(self._owner)
            try:
                yield stream
            finally:
                # Return ownership to the allocating stream before another request
                # or a deallocation. This also orders calls from different streams.
                if stream != self._owner:
                    self._owner.wait_stream(stream)
        finally:
            self._lock.release()

    @torch.inference_mode()
    def add(self, name, state_dict, *, verify=True):
        """Register a complete checkpoint while on the base. Buffers must stay fixed."""
        with self._operation() as stream:
            if stream != self._owner or self.current is not None:
                raise VersionError("add on the construction stream with the base active")
            if name is None or name in self._names:
                raise VersionError("reserved or duplicate version name")
            original = self._model.state_dict()
            if set(original) != set(state_dict):
                raise VersionError("checkpoint keys differ from the base")
            parts = {k: {} for k in self._stores}
            parameters = dict(self._model.named_parameters())
            for key, base in original.items():
                t = state_dict[key]
                if not isinstance(t, torch.Tensor) or not isinstance(base, torch.Tensor):
                    raise VersionError("expected tensor-only state dicts")
                if t.shape != base.shape:
                    raise VersionError(f"wrong shape for {key}")
                if key in parameters:
                    prefix, local = key.split(".", 1)
                    parts[prefix][local] = t
                else:
                    supplied = t.detach().cpu().contiguous().view(-1).view(torch.uint8)
                    original_bits = base.cpu().contiguous().view(-1).view(torch.uint8)
                    if t.dtype != base.dtype or not torch.equal(supplied, original_bits):
                        raise VersionError(f"buffer {key} must stay fixed")
            total = 0
            try:
                for key, store in self._stores.items():
                    total += store.add(name, parts[key], verify=verify)["bytes"]
            except BaseException:
                # A device failure can leave an in-place write incomplete.
                self._failed = True
                raise
            self._names.add(name)
            return {"bytes": total, "layers": len(parts)}

    def _check(self, name):
        if name is not None and name not in self._names:
            raise VersionError(f"unknown version {name!r}")

    def _switch(self, store, name):
        try:
            store.use(name)
        except BaseException:
            self._failed = True
            raise

    def _serial(self, name):
        for store in self._stores.values():
            self._switch(store, name)
        self.current = name

    @torch.inference_mode()
    def use(self, name):
        """Switch every stage without running inference."""
        with self._operation():
            self._check(name)
            self._serial(name)

    def _pipeline(self, name, value, compute):
        updates = self._updates
        updates.wait_stream(compute)  # previous inference must finish before mutation
        stores = iter(self._stores.values())

        def enqueue():
            store = next(stores, None)
            if store is not None:
                with torch.cuda.stream(updates):
                    self._switch(store, name)
                    return updates.record_event()

        try:
            ready = enqueue()
            for key, layer in self._layers:
                if key in self._stores:
                    compute.wait_event(ready)
                    ready = enqueue()  # next weighted stage can switch during this forward
                value = layer(value)
            self.current = name
            return value
        finally:
            # On errors a prefetched stage may still be writing weights.
            compute.wait_stream(updates)

    @torch.inference_mode()
    def __call__(self, name, value, *, overlap=True):
        """Return the first forward output for name. CPU always executes serially."""
        with self._operation() as compute:
            self._check(name)
            previous = self.current
            try:
                if compute is not None and overlap and previous != name:
                    return self._pipeline(name, value, compute)
                if previous != name:
                    self._serial(name)
                for _, layer in self._layers:
                    value = layer(value)
                return value
            except BaseException:
                if not self._failed and previous != name:
                    self._serial(previous)
                raise
