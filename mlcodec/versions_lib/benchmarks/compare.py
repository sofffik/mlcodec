"""Compare alternating causal-LM versions with identical inputs.

Run after installing mlcodec-versions. With no checkpoint this is an offline smoke
test. Pass --base alone for controlled changes to a pretrained model, or also
--a and --b for two real, compatible fine-tunes. Checkpoints use safetensors.
"""
import argparse
import copy
import gc
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from torch import nn

import mlcodec_versions as versions


METHODS = ["upload", "via_base", "fused", "resident", "pair"]


class TinyLM(nn.Module):
    """Single causal attention layer for an offline test without Transformers."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(128, 32)
        self.qkv = nn.Linear(32, 96)
        self.projection = nn.Linear(32, 128)

    def forward(self, ids):
        q, k, v = self.qkv(self.embedding(ids)).unsqueeze(1).chunk(3, dim=-1)
        x = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.projection(x.squeeze(1))


def _bits(t):
    return t.detach().reshape(-1).contiguous().view(torch.uint8).cpu()


def _layout(model):
    # Preserve alias relationships. A tied output head must stay tied in all versions.
    first = {}
    return {name: (first.setdefault(id(p), name), tuple(p.shape), p.dtype)
            for name, p in model.named_parameters(remove_duplicate=False)}


def _compatible(base, other):
    if type(other) is not type(base) or _layout(other) != _layout(base):
        raise ValueError("different architecture, parameter shapes, dtypes or weight tying")
    left, right = dict(base.named_buffers()), dict(other.named_buffers())
    if left.keys() != right.keys() or any(
        t.shape != right[k].shape or t.dtype != right[k].dtype or
        not torch.equal(_bits(t), _bits(right[k])) for k, t in left.items()
    ):
        raise ValueError("model buffers differ and cannot be switched")
    for key in ("num_attention_heads", "num_key_value_heads", "head_dim", "rope_theta",
                "hidden_act", "rms_norm_eps", "layer_norm_epsilon", "sliding_window"):
        if getattr(getattr(base, "config", None), key, None) != getattr(
                getattr(other, "config", None), key, None):
            raise ValueError(f"incompatible model configuration for {key}")


def _models(args):
    dtype = getattr(torch, args.dtype)
    if args.base or args.tiny_hf:
        from transformers import AutoConfig, AutoModelForCausalLM, LlamaConfig

        def load(path):
            opts = dict(local_files_only=args.local_files_only, trust_remote_code=False)
            config = AutoConfig.from_pretrained(path, **opts)
            # Transformers 4 reads newer Llama configs but otherwise silently falls
            # back to theta=10000 when theta is nested under rope_parameters.
            rope = getattr(config, "rope_parameters", None)
            if config.model_type == "llama" and isinstance(rope, dict) and hasattr(config, "rope_theta"):
                if rope.get("rope_type") != "default" or "rope_theta" not in rope:
                    raise ValueError("load non-default nested RoPE with a compatible Transformers release")
                config.rope_theta = rope["rope_theta"]
            return AutoModelForCausalLM.from_pretrained(
                path, config=config, use_safetensors=True, dtype=dtype, **opts
            ).eval().to(dtype=dtype)

        if args.base:
            base = load(args.base)
        else:
            config = LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64,
                                 num_hidden_layers=2, num_attention_heads=4,
                                 num_key_value_heads=2, max_position_embeddings=512)
            base = AutoModelForCausalLM.from_config(config).eval().to(dtype=dtype)
        vocab = base.get_input_embeddings().num_embeddings
    else:
        base = TinyLM().eval().to(dtype=dtype)
        vocab = base.embedding.num_embeddings
    if args.a:
        targets = {"a": load(args.a), "b": load(args.b)}
    else:
        targets = {}
        for name, step in (("a", 20), ("b", 3)):
            model = copy.deepcopy(base)
            for p in model.parameters():
                sample = p.view(-1)[::step]
                sample.copy_(torch.nextafter(sample, torch.ones_like(sample)))
            targets[name] = model
    for model in targets.values():
        _compatible(base, model)
    ids = torch.randint(vocab, (1, args.prompt_length),
                        generator=torch.Generator().manual_seed(args.seed))
    return base, targets, ids


def _logits(model, ids):
    # Each step starts a new request. Never share an attention cache across versions.
    if isinstance(model, TinyLM):
        return model(ids)[:, -1, :]
    return model(input_ids=ids, use_cache=True).logits[:, -1, :]


def _check(model, ref, ids, expected):
    params = dict(model.named_parameters())
    for key, value in ref.named_parameters():
        if not torch.equal(_bits(params[key]), _bits(value)):
            raise AssertionError(f"weight mismatch: {key}")
    logits = _logits(model, ids).cpu()
    if not torch.isfinite(logits).all() or not torch.equal(logits, expected):
        raise AssertionError("first-token logits differ from the independently loaded model")


def _upload(model, states, device):
    # A single bulk copy avoids charging the upload baseline per-parameter launch overhead.
    params = dict(model.named_parameters())
    dtype = next(iter(params.values())).dtype
    flat = torch.empty(sum(p.numel() for p in params.values()), device=device, dtype=dtype)
    host = {name: torch.empty(flat.numel(), dtype=dtype, pin_memory=device == "cuda")
            for name in states}
    start = 0
    for key, p in params.items():
        end = start + p.numel()
        if p.dtype != dtype:
            raise ValueError("the bulk-upload baseline requires one parameter dtype")
        p.data = flat[start:end].view_as(p)
        for name in host:
            host[name][start:end].copy_(states[name][key].reshape(-1))
        start = end

    def switch(name):
        flat.copy_(host[name], non_blocking=device == "cuda")
        return model

    return switch


def _route(method, base, targets, device):
    if method == "resident":
        models = {name: copy.deepcopy(m).to(device) for name, m in targets.items()}
        return models.__getitem__, {"working_copies": 2}, None
    model = copy.deepcopy(base).to(device)
    states = {name: dict(m.named_parameters()) for name, m in targets.items()}
    if method == "upload":
        return _upload(model, states, device), {"working_copies": 1, "pinned_host": device == "cuda"}, None
    store = versions.VersionStore(model)
    details = {"working_copies": 1, "delta_bytes": {}}
    for name, sd in states.items():
        details["delta_bytes"][name] = store.add(name, sd, verify=False)["bytes"]
    if method == "pair":
        details["pair_bytes"] = store.add_pair("a", "b")["bytes"]

    def switch(name):
        if method == "via_base":
            store.use(None)
        store.use(name)
        return model

    return switch, details, store


def _stats(samples):
    median, p95 = np.percentile(samples, [50, 95])
    return {"p50_ms": float(median), "p95_ms": float(p95), "samples": len(samples)}


def _measure(method, base, targets, ids, expected, args):
    cuda = args.device == "cuda"
    gc.collect()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    switch, details, store = _route(method, base, targets, args.device)
    for name in ("a", "b", "a"):
        _check(switch(name), targets[name], ids, expected[name])

    def run(with_token):
        def step(name):
            model = switch(name)
            if with_token:
                return _logits(model, ids).argmax(-1).item()

        for _ in range(args.warmup):
            step("b")
            step("a")
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        samples = []
        for _ in range(args.repeats):
            for name in ("b", "a"):
                start = time.perf_counter_ns()
                token = step(name)
                if cuda:
                    torch.cuda.synchronize()
                samples.append((time.perf_counter_ns() - start) / 1e6)
                if with_token and token != expected[name].argmax(-1).item():
                    raise AssertionError(f"wrong greedy token for version {name}")
        return {**_stats(samples),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated() if cuda else None}

    # Separate runs avoid synchronizing between the switch and the forward pass.
    result = {"switch": run(False), "ttft": run(True), "verified": True, **details}
    if store is not None and hasattr(store, "cache_info"):
        result["cache"] = store.cache_info()
    return result


@torch.no_grad()
def compare(args):
    torch.manual_seed(args.seed)
    base, targets, ids = _models(args)
    ids = ids.to(args.device)
    expected = {}
    for name, model in targets.items():
        expected[name] = _logits(model.to(args.device), ids).cpu().clone()
        model.cpu()
    cuda = args.device == "cuda"
    results = {}
    for method in args.methods:
        try:
            results[method] = _measure(method, base, targets, ids, expected, args)
        except torch.cuda.OutOfMemoryError:
            if not cuda:
                raise
            results[method] = {"error": "CUDA out of memory", "verified": False}
    backend = "torch"
    if cuda and versions._kernels():
        backend = "triton"
    elif not cuda and hasattr(versions._native, "decode"):
        backend = "C++/NumPy"
    return {
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__,
            "transformers": version("transformers") if args.base or args.tiny_hf else None,
            "device": args.device, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name() if cuda else None,
            "cpu_threads": torch.get_num_threads(),
            "switch_backend": backend,
        },
        "workload": {
            "base": args.base or ("tiny-random-llama" if args.tiny_hf else "tiny-random-causal"),
            "a": args.a, "b": args.b, "synthetic_deltas": not bool(args.a),
            "architecture": type(base).__name__, "local_files_only": args.local_files_only,
            "dtype": args.dtype, "parameters": sum(p.numel() for p in base.parameters()),
            "weight_bytes": sum(p.nbytes for p in base.parameters()),
            "rope_theta": getattr(getattr(base, "config", None), "rope_theta", None),
            "prompt_length": args.prompt_length, "seed": args.seed,
            "warmup_cycles": args.warmup, "measured_cycles": args.repeats,
        },
        "measurement": (
            "Each cycle alternates A to B and B to A. Separate wall-clock runs for switch "
            "and switch through first greedy token on host. Input IDs already on device. "
            "CUDA synchronized. Peaks are total allocated CUDA bytes during warm runs. "
            "Upload uses one pinned CPU transfer on CUDA. Resident uses model selection."
        ),
        "results": results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--base", help="HF model ID or directory")
    source.add_argument("--tiny-hf", action="store_true", help="offline random tiny Llama")
    parser.add_argument("--a", help="first full HF fine-tune")
    parser.add_argument("--b", help="second full HF fine-tune")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"],
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["bfloat16", "float16"], default="float16")
    parser.add_argument("--methods", choices=METHODS, nargs="+",
                        help="measure just these methods, default all available")
    parser.add_argument("--threads", type=int, default=1, help="PyTorch intra-op CPU threads")
    parser.add_argument("--prompt-length", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=20, help="measured A-B-A cycles")
    parser.add_argument("--warmup", type=int, default=3, help="extra warmup cycles")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path, help="also write the JSON report here")
    args = parser.parse_args(argv)
    if (args.a or args.b) and not (args.base and args.a and args.b):
        parser.error("use --base, --a and --b together for real fine-tunes")
    if args.repeats < 1 or args.warmup < 0 or args.prompt_length < 1:
        parser.error("repeats and prompt length must be positive, warmup must be nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu for a CPU measurement")
    if args.threads < 1:
        parser.error("threads must be positive")
    if args.methods is None:
        args.methods = METHODS if hasattr(versions.VersionStore, "add_pair") else METHODS[:-1]
    if "pair" in args.methods and not hasattr(versions.VersionStore, "add_pair"):
        parser.error("the installed VersionStore has no add_pair() method")
    torch.set_num_threads(args.threads)
    result = compare(args)
    report = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
