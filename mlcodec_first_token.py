"""Prompt prefill and optional fixed-shape CUDA replay for inference.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0.
Commercial use requires a separate written licence. See LICENSE.md.
"""
from functools import lru_cache
import inspect

import torch

__all__ = ["prefill", "FirstTokenGraph"]


@lru_cache(maxsize=64)
def _projection_kwargs(model_type):
    # Older models accept arbitrary kwargs without supporting a sliced LM head.
    try:
        parameters = inspect.signature(model_type.forward).parameters
    except (ValueError, TypeError):
        return {}
    for key in ("logits_to_keep", "num_logits_to_keep"):
        if key in parameters:
            return {key: 1}
    return {}


@torch.inference_mode()
def prefill(model, input_ids, **kwargs):
    """Process the complete prompt and return the HF output with a fresh KV cache.

    The batch should end at the last real token (use left padding). Finish
    generation on these same weights before selecting another version.
    """
    if kwargs.get("past_key_values") is not None:
        raise ValueError("prefill starts a new request with a fresh KV cache")
    options = {**_projection_kwargs(type(model)), "use_cache": True, **kwargs}
    return model(input_ids=input_ids, **options)


def _last_logits(model, ids):
    return prefill(model, ids).logits[:, -1, :]


class FirstTokenGraph:
    """Capture one eval model's forward and greedy selection, never its switches.

    Construct after binding the model to its store. Use a fixed batch and
    prompt length, one CUDA stream and stable parameter/buffer addresses.
    For generation that needs the output KV cache, use prefill() instead.
    """

    @torch.inference_mode()
    def __init__(self, model, example_ids, *, logits_fn=_last_logits):
        if not example_ids.is_cuda:
            raise ValueError("FirstTokenGraph requires CUDA input IDs")
        if model.training or example_ids.ndim != 2 or not example_ids.numel():
            raise ValueError("expected an eval model and a nonempty 2D prompt")
        if any(p.device != example_ids.device for p in model.parameters()):
            raise ValueError("all parameters and input IDs must share a CUDA device")
        self._model = model
        self._ids = example_ids.contiguous().clone()
        self._owner = torch.cuda.current_stream(example_ids.device)
        with torch.cuda.device(example_ids.device):
            side = torch.cuda.Stream()
            side.wait_stream(self._owner)
            with torch.cuda.stream(side):
                for _ in range(3):
                    logits_fn(model, self._ids).argmax(-1)
            self._owner.wait_stream(side)
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, stream=side):
                self._logits = logits_fn(model, self._ids)
                self._tokens = self._logits.argmax(-1)

    @torch.inference_mode()
    def __call__(self, input_ids):
        """Return one independent greedy token per row of a new unpadded prompt."""
        if (input_ids.shape != self._ids.shape or input_ids.device != self._ids.device
                or input_ids.dtype != self._ids.dtype):
            raise ValueError("input shape, dtype and device must match capture")
        if self._model.training or torch.cuda.current_stream(input_ids.device) != self._owner:
            raise RuntimeError("use the original eval model and CUDA stream")
        self._ids.copy_(input_ids)
        self._graph.replay()
        # The next replay will overwrite the graph's private output.
        return self._tokens.clone()
