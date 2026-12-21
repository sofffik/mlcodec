"""Register a local dense linear LoRA adapter as a merged inference version.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0.
Commercial use requires a separate written licence. See LICENSE.md.
"""
from collections import Counter
from functools import partial
import json
import math
from pathlib import Path
import re

import torch

if __package__:
    from .mlcodec_versions import VersionError
else:
    from mlcodec_versions import VersionError

__all__ = ["add_lora"]

_KEY = re.compile(r"(?:(.+)\.)?lora_([AB])(?:\.([^.]+))?\.weight")
_DTYPES = (torch.float16, torch.bfloat16)
_PREFIX = "base_model.model"


def _read(source):
    if isinstance(source, dict):
        return source, {}
    path = Path(source)
    if path.is_dir():
        path = path / "adapter_model.safetensors"
    if path.suffix != ".safetensors" or not path.is_file():
        raise VersionError("expected a local .safetensors adapter or a PEFT directory")
    config = {}
    cfg = path.with_name("adapter_config.json")
    if path.name == "adapter_model.safetensors" and cfg.is_file():
        try:
            config = json.loads(cfg.read_text(encoding="utf-8"))
        except (ValueError, RecursionError) as exc:
            raise VersionError("invalid adapter_config.json") from exc
        if not isinstance(config, dict) or config.get("peft_type", "LORA") != "LORA":
            raise VersionError("expected a LoRA configuration")
        if config.get("init_lora_weights", True) not in (True, False, "gaussian"):
            raise VersionError("unsupported LoRA initialization")
        if config.get("bias", "none") != "none":
            raise VersionError("unsupported LoRA bias")
        for option in ("use_rslora", "use_dora", "fan_in_fan_out", "lora_bias",
                       "rank_pattern", "alpha_pattern", "modules_to_save", "target_parameters",
                       "layer_replication", "trainable_token_indices", "alora_invocation_tokens"):
            if config.get(option):
                raise VersionError(f"unsupported LoRA option {option}")
    try:
        from safetensors.torch import load_file
    except ImportError as exc:
        raise ImportError("Install safetensors to import a local LoRA file") from exc
    return load_file(str(path), device="cpu"), config


def _pairs(tensors):
    if not tensors:
        raise VersionError("empty LoRA adapter")
    pairs, tags = {}, set()
    for key, tensor in tensors.items():
        match = _KEY.fullmatch(key) if isinstance(key, str) else None
        if match is None:
            raise VersionError(f"unsupported adapter key {key!r}")
        layer, side, tag = match.groups()
        tags.add(tag)
        if len(tags) != 1:
            raise VersionError("expected a single consistent adapter name")
        if (not isinstance(tensor, torch.Tensor) or tensor.ndim != 2 or not tensor.numel()
                or tensor.layout != torch.strided or tensor.device.type == "meta"
                or tensor.dtype not in _DTYPES + (torch.float32,)):
            raise VersionError(f"{key!r} must be a dense FP16, BF16 or FP32 matrix")
        pairs.setdefault(layer or "", {})[side] = tensor.detach()
    return pairs


def _target(modules, name):
    # Strip the PEFT wrapper exactly once. Never pick targets by suffix.
    candidates = [name]
    if name == _PREFIX or name.startswith(_PREFIX + "."):
        candidates.append(name[len(_PREFIX) + 1:])
    valid = [k for k in candidates if type(modules.get(k)) is torch.nn.Linear]
    if len(valid) != 1:
        raise VersionError(f"{name!r} must identify exactly one ordinary nn.Linear")
    return valid[0]


@torch.autocast("cpu", enabled=False)
def _merge(weight, a, b, scale, rows):
    # A is reused for every row block. Only one merged serving-dtype tensor
    # is returned to the ordinary packer, with FP32 work limited to a block.
    out = torch.empty(weight.shape, device="cpu", dtype=weight.dtype)
    left = a.to(device="cpu", dtype=torch.float32)
    for i in range(0, weight.shape[0], rows):
        sl = slice(i, i + rows)
        update = torch.mm(b[sl].to(device="cpu", dtype=torch.float32), left)
        update.mul_(scale).add_(weight[sl].to(device="cpu", dtype=torch.float32))
        out[sl].copy_(update)
        if not torch.isfinite(out[sl]).all():
            raise VersionError("nonfinite LoRA merge or overflow at serving precision")
    return out


class _MergedLayers:
    def __init__(self, getters):
        self.getters = getters

    def _mlcv_tensors(self):
        return self.getters


@torch.inference_mode()
def add_lora(store, name, source, *, alpha=None, rank=None, chunk_rows=256,
             verify=True, streaming=False):
    """Pack W + (alpha / rank) * (B @ A) into an ordinary switchable version.

    Pass a tensor dictionary, a local safetensors file or a PEFT directory.
    Alpha is required unless provided by adapter_config.json. Rank defaults
    to the common rank of the factors. The previous selection is restored.
    """
    if type(chunk_rows) is not int or chunk_rows <= 0:
        raise VersionError("chunk_rows must be a positive integer")
    if type(streaming) is not bool or type(verify) is not bool:
        raise VersionError("streaming and verify must be booleans")
    tensors, config = _read(source)
    if alpha is None:
        alpha = config.get("lora_alpha")
    if (type(alpha) not in (float, int) or not 0 < alpha <= torch.finfo(torch.float32).max
            or not math.isfinite(alpha) or config.get("lora_alpha", alpha) != alpha):
        raise VersionError("provide positive finite alpha matching the LoRA configuration")
    if rank is None:
        rank = config.get("r")
    if rank is not None and (type(rank) is not int or rank <= 0 or config.get("r", rank) != rank):
        raise VersionError("provide a positive integer rank matching the LoRA configuration")

    modules = dict(store.model.named_modules())
    counts = Counter(id(p) for _, p in store.model.named_parameters(remove_duplicate=False))
    getters = {}
    for layer, sides in _pairs(tensors).items():
        if set(sides) != {"A", "B"}:
            raise VersionError(f"incomplete LoRA pair for {layer!r}")
        key = _target(modules, layer)
        pname = f"{key}.weight" if key else "weight"
        weight = modules[key].weight
        if weight.dtype not in _DTYPES or counts[id(weight)] != 1 or pname in getters:
            raise VersionError(f"{pname!r} must be an untied FP16 or BF16 weight targeted once")
        a, b = sides["A"], sides["B"]
        if rank is None:
            rank = a.shape[0]
        if a.shape != (rank, weight.shape[1]) or b.shape != (weight.shape[0], rank):
            raise VersionError(f"LoRA shapes or rank do not match {pname!r}")
        getters[pname] = partial(_merge, weight, a, b, alpha / rank, chunk_rows)

    # VersionStore.add selects the base before resolving the layer getters.
    previous = store.current
    try:
        return store.add(name, _MergedLayers(getters), verify=verify, streaming=streaming)
    finally:
        if store.current != previous:
            store.use(previous)
