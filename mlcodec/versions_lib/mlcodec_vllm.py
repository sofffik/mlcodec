"""Experimental, synchronous, single-worker vLLM integration for dense text models.

Use export_worker_weights on a fresh fine-tuned LLM instance, then add that
snapshot to the compatible base LLM. See docs/vllm.md for the execution contract.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0.
"""
import json
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from threading import Lock

import torch

if __package__:
    from .mlcodec_versions import VersionError, VersionStore
else:
    from mlcodec_versions import VersionError, VersionStore

__all__ = ["OfflineVersions", "export_worker_weights"]
_FORMAT = "mlcodec-vllm-worker-v1"
_ARCHS = {"llama": "LlamaForCausalLM", "qwen2": "Qwen2ForCausalLM"}


def _require_idle(engine):
    if engine.has_unfinished_requests():
        raise VersionError("vLLM still has unfinished requests")


def _check_engine(engine):
    # A callback must run in this very process. A distributed or remote
    # executor cannot own this store or synchronize with this lock.
    config = engine.vllm_config
    parallel = config.parallel_config
    model = config.model_config
    if (type(engine.engine_core).__name__ != "InprocClient"
            or parallel.world_size_across_dp != 1
            or parallel.distributed_executor_backend != "uni"):
        raise VersionError("requires one in-process vLLM worker with the uni executor")
    if not model.enforce_eager:
        raise VersionError("set enforce_eager=True before constructing the LLM")
    if config.cache_config.enable_prefix_caching is not False:
        raise VersionError("set enable_prefix_caching=False before constructing the LLM")
    offload = config.offload_config
    if (model.quantization is not None or config.speculative_config is not None
            or config.lora_config is not None or config.kv_transfer_config is not None
            or offload.uva.cpu_offload_gb or offload.prefetch.offload_group_size):
        raise VersionError("quantization, speculation, LoRA, KV transfer and offload are unsupported")
    if model.hf_config.model_type not in _ARCHS:
        raise VersionError("only native Llama and Qwen2 dense text models are supported")
    _require_idle(engine)


@contextmanager
def _exclusive(llm):
    engine = llm.llm_engine
    lock = vars(engine).setdefault("_mlcv_lock", Lock())
    if not lock.acquire(blocking=False):
        raise VersionError("another operation owns this vLLM instance")
    try:
        _check_engine(engine)
        yield engine
    finally:
        lock.release()


def _sync(model):
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _worker(llm, expected=None):
    # InprocClient + uni run this callback locally. Keep the live reference
    # here rather than sending the model or its tensors through an RPC result.
    seen = []
    llm.apply_model(lambda model: seen.append(model))
    if len(seen) != 1:
        raise VersionError("expected one in-process worker model")
    model = seen[0]
    if expected is not None:
        if model is not expected:
            raise VersionError("the vLLM worker model changed, restart with a fresh engine")
        _sync(model)
        return model
    kind = llm.llm_engine.vllm_config.model_config.hf_config.model_type
    if type(model).__name__ != _ARCHS[kind] or model.training:
        raise VersionError("requires the native vLLM model in evaluation mode")
    params = list(model.parameters())
    if not params or len({p.device for p in params}) != 1:
        raise VersionError("all parameters must be on the same device")
    if any(not p.is_contiguous() or p.dtype not in (torch.float16, torch.bfloat16, torch.float32)
           for p in params):
        raise VersionError("requires contiguous, unquantized floating point parameters")
    # The same Parameter can be tied and is enumerated once by parameters().
    # Distinct objects backed by a shared allocation would lose that relation.
    if len({p.untyped_storage().data_ptr() for p in params}) != len(params):
        raise VersionError("distinct parameters share storage")
    _sync(model)
    return model


def _signature(engine):
    hf = engine.vllm_config.model_config.hf_config
    keys = ("model_type", "hidden_size", "intermediate_size", "num_hidden_layers",
            "num_attention_heads", "num_key_value_heads", "head_dim", "hidden_act",
            "vocab_size", "tie_word_embeddings", "rope_theta", "rope_scaling",
            "rope_parameters", "max_position_embeddings", "rms_norm_eps", "sliding_window")
    try:
        runtime = version("vllm")
    except PackageNotFoundError:
        runtime = "source"
    return {"format": _FORMAT, "vllm": runtime, "architecture": json.dumps(
        {k: getattr(hf, k, None) for k in keys}, sort_keys=True)}


def export_worker_weights(llm, path):
    """Write the worker's already fused, padded parameter layout to safetensors."""
    from safetensors.torch import save_file

    with _exclusive(llm) as engine:
        if getattr(engine, "_mlcv_attached", False):
            raise VersionError("export from a fresh engine before attaching a store")
        model = _worker(llm)
        state = {k: p.detach().cpu() for k, p in model.named_parameters()}
        save_file(state, str(path), metadata=_signature(engine))


class OfflineVersions:
    """Own a fresh offline LLM. Send every request through generate() after attachment."""

    def __init__(self, llm):
        self._llm = llm
        self._failed = False
        with _exclusive(llm) as engine, torch.inference_mode():
            if getattr(engine, "_mlcv_attached", False):
                raise VersionError("a store is already attached to this engine")
            model = _worker(llm)
            self._store = VersionStore(model)
            self._signature = _signature(engine)
            engine._mlcv_attached = True
            _sync(model)

    def _check(self):
        if self._failed:
            raise VersionError("previous operation failed, restart with a fresh vLLM engine")
        _worker(self._llm, self._store.model)

    def add(self, name, path):
        """Register an exact worker snapshot. Never treat missing packed weights as unchanged."""
        from safetensors import safe_open

        with _exclusive(self._llm), torch.inference_mode():
            self._check()
            if not isinstance(name, str) or not name or name in self._store.versions:
                raise VersionError("choose a new, non-empty version name")
            with safe_open(str(path), framework="pt", device="cpu") as file:
                if file.metadata() != self._signature:
                    raise VersionError("incompatible snapshot, use export_worker_weights on a matching engine")
                params = dict(self._store.model.named_parameters())
                if set(file.keys()) != set(params):
                    raise VersionError("snapshot does not match the worker's packed parameter names")
                # Use the same open file for validation and packing. Views are CPU mapped.
                weights = {k: file.get_tensor(k) for k in params}
                for k, p in params.items():
                    if weights[k].shape != p.shape or weights[k].dtype != p.dtype:
                        raise VersionError(f"incompatible shape or dtype for {k}")
                try:
                    info = self._store.add(name, weights, verify=True)
                    _sync(self._store.model)
                    return info
                except Exception:
                    self._failed = True
                    raise

    def generate(self, name, prompts, sampling_params, *, verify=False):
        """Select one version (None for base) and finish the whole batch before releasing it."""
        with _exclusive(self._llm) as engine:
            self._check()
            if name is not None and name not in self._store.versions:
                raise VersionError(f"unknown version {name!r}")
            try:
                with torch.inference_mode():
                    self._store.use(name, verify=verify)
                    _sync(self._store.model)
                result = self._llm.generate(prompts, sampling_params=sampling_params, use_tqdm=False)
                _sync(self._store.model)
                _require_idle(engine)
                if any(not output.finished for output in result):
                    raise VersionError("vLLM returned unfinished outputs")
                return result
            except Exception:
                self._failed = True
                raise
