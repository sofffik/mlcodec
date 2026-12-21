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
from mlcodec_first_token import FirstTokenGraph, _projection_kwargs, prefill


METHODS = ["upload", "via_base", "fused", "resident", "pair"]


class TinyLM(nn.Module):
    """Single causal attention layer for an offline test without Transformers."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(128, 32)
        self.qkv = nn.Linear(32, 96)
        self.projection = nn.Linear(32, 128)

    def forward(self, ids, *, logits_to_keep=0):
        q, k, v = self.qkv(self.embedding(ids)).unsqueeze(1).chunk(3, dim=-1)
        x = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.projection(x.squeeze(1)[:, -logits_to_keep:, :])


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
    if isinstance(model, TinyLM):
        return model(ids, logits_to_keep=1)[:, -1, :]
    return prefill(model, ids).logits[:, -1, :]


def _check(model, ref, ids, expected):
    params = dict(model.named_parameters())
    for key, value in ref.named_parameters():
        if not torch.equal(_bits(params[key]), _bits(value)):
            raise AssertionError(f"weight mismatch: {key}")
    logits = _logits(model, ids).cpu()
    if not torch.isfinite(logits).all() or not torch.equal(logits, expected):
        raise AssertionError("first-token logits differ from the independently loaded model")


def _upload(store, states):
    # A single bulk copy avoids charging the upload baseline per-parameter launch overhead.
    # Use the existing parameter storage so setup never needs a second flat device buffer.
    model = store.model
    params = dict(model.named_parameters())
    dtype = next(iter(params.values())).dtype
    if dtype not in (torch.float16, torch.bfloat16) or any(p.dtype != dtype for p in params.values()):
        raise ValueError("the bulk-upload baseline requires one 16-bit parameter dtype")
    flat = store.flat.view(dtype)
    pinned = flat.is_cuda
    host = {name: torch.empty(flat.numel(), dtype=dtype, device="cpu", pin_memory=pinned)
            for name in states}
    start = 0
    for key, p in params.items():
        end = start + p.numel()
        for name in host:
            host[name][start:end].copy_(states[name][key].reshape(-1))
        start = end

    def switch(name):
        flat.copy_(host[name], non_blocking=pinned)
        return model

    return switch


def _route(method, base, targets, device, pair_mode, switch_threads=1, streaming=False):
    if method == "resident":
        models = {name: copy.deepcopy(m).to(device) for name, m in targets.items()}
        return models.__getitem__, {"working_copies": 2, "host_staged": False}, None
    if method == "pair_shared":
        pair_mode = "shared"
    staged = torch.device(device).type == "cuda" and (
        method == "upload" or (method == "pair" and pair_mode == "exclusive")
    )
    # Assemble the active pair on the host. Only the current working weights
    # and its resident shortcut need to cross to CUDA, never both base deltas.
    config = {"cpu_threads": switch_threads} if switch_threads != 1 else {}
    build = {"streaming": True} if streaming else {}
    store = versions.VersionStore(copy.deepcopy(base).to("cpu" if staged else device), **config)
    states = {name: dict(m.named_parameters()) for name, m in targets.items()}
    details = {"working_copies": 1, "host_staged": staged}
    if method != "upload":
        details["delta_bytes"] = {
            name: store.add(name, sd, verify=False, **build)["bytes"] for name, sd in states.items()
        }
    if method in ("pair", "pair_shared"):
        details["pair_mode"] = pair_mode
        pair = store.add_pair("a", "b", exclusive=pair_mode == "exclusive", **build)
        details["pair_bytes"] = pair["bytes"]
        details["pair_levels"] = pair["levels"]
        store.prepare_pair("a", "b", verify=False)
    if staged:
        store = store.copy_to(device)
    if method == "upload":
        details["pinned_host"] = store.flat.is_cuda
        return _upload(store, states), details, None

    def switch(name):
        if method == "via_base":
            store.use(None)
        store.use(name)
        return store.model

    return switch, details, store


def _stats(samples):
    median, p95 = np.percentile(samples, [50, 95])
    return {"p50_ms": float(median), "p95_ms": float(p95), "samples": len(samples)}


def _measure_graph(switch, ids, expected, args):
    """Use one graph per distinct set of parameter addresses. Keep weights mutable."""
    graphs = {}
    # Replay on two versions and a different prompt before recording any timings.
    torch.cuda.reset_peak_memory_stats()
    for name in ("a", "b", "a"):
        model = switch(name)
        if id(model) not in graphs:
            graphs[id(model)] = FirstTokenGraph(model, ids, logits_fn=_logits)
        graph = graphs[id(model)]
        other = ids.clone()
        other[:, -1] = (other[:, -1] == 0).long()
        for prompt, ref in ((other, _logits(model, other).cpu()), (ids, expected[name])):
            predicted = graph(prompt).item()
            if not torch.equal(graph._logits.cpu(), ref) or predicted != ref.argmax(-1).item():
                raise AssertionError(f"graph mismatch for {name}")
    setup_peak = torch.cuda.max_memory_allocated()
    tokens = {name: logits.argmax(-1).item() for name, logits in expected.items()}

    def step(name):
        model = switch(name)
        return graphs[id(model)](ids).item()

    for _ in range(args.warmup):
        step("b")
        step("a")
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(args.repeats):
        for name in ("b", "a"):
            start = time.perf_counter_ns()
            got = step(name)
            times.append((time.perf_counter_ns() - start) / 1e6)
            if got != tokens[name]:
                raise AssertionError(f"wrong graph token for {name}")
    return {**_stats(times), "verified": True, "graphs": len(graphs),
            "setup_peak_allocated_bytes": setup_peak,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated()}


def _measure(method, base, targets, ids, expected, args):
    cuda = args.device == "cuda"
    gc.collect()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    switch, details, store = _route(method, base, targets, args.device, args.pair_mode,
                                    args.switch_threads, args.streaming)
    if cuda:
        torch.cuda.synchronize()
    details["setup_peak_allocated_bytes"] = torch.cuda.max_memory_allocated() if cuda else None
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    for name in ("a", "b", "a"):
        _check(switch(name), targets[name], ids, expected[name])

    details["preflight_peak_allocated_bytes"] = torch.cuda.max_memory_allocated() if cuda else None
    reference_tokens = {name: logits.argmax(-1).item() for name, logits in expected.items()}
    wait = torch.cuda.current_stream().synchronize if cuda else None

    def step(name, metric):
        model = switch(name)
        if metric == "ttft":
            # Only the selected token crosses to the host. item() already waits
            # for the preceding switch and forward on this stream.
            return _logits(model, ids).argmax(-1).item()
        if wait is not None:
            wait()

    metrics = ("switch", "ttft")
    for _ in range(args.warmup):
        for metric in metrics:
            step("b", metric)
            step("a", metric)
    samples = {key: [] for key in metrics}
    peaks = {key: 0 if cuda else None for key in metrics}
    for cycle in range(args.repeats):
        # Use complete A-B-A cycles so both timings start from identical weights.
        # Alternate the order to reduce drift due to clocks and warm caches.
        order = metrics[::-1] if (cycle + args.reverse_order) % 2 else metrics
        for metric in order:
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            for name in ("b", "a"):
                start = time.perf_counter_ns()
                token = step(name, metric)
                elapsed = time.perf_counter_ns() - start
                samples[metric].append(elapsed / 1e6)
                if metric == "ttft" and token != reference_tokens[name]:
                    raise AssertionError(f"wrong greedy token for version {name}")
            if cuda:
                peaks[metric] = max(peaks[metric], torch.cuda.max_memory_allocated())

    result = {"verified": True, **details}
    for metric in metrics:
        result[metric] = {**_stats(samples[metric]), "peak_allocated_bytes": peaks[metric]}
    if store is not None and hasattr(store, "cache_info"):
        result["cache"] = store.cache_info()
    if args.cuda_graph:
        # Keep eager timings available if this model cannot be captured.
        try:
            result["graph_ttft"] = _measure_graph(switch, ids, expected, args)
        except (RuntimeError, AssertionError) as exc:
            result["graph_ttft"] = {"verified": False, "error": str(exc)[:500]}
    return result


@torch.inference_mode()
def compare(args):
    torch.manual_seed(args.seed)
    base, targets, ids = _models(args)
    ids = ids.to(args.device)
    expected = {}
    for name, model in targets.items():
        expected[name] = _logits(model.to(args.device), ids).cpu()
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
    elif not cuda:
        backend = "NumPy"
    return {
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__,
            "transformers": version("transformers") if args.base or args.tiny_hf else None,
            "device": args.device, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name() if cuda else None,
            "cpu_threads": torch.get_num_threads(),
            "switch_threads": args.switch_threads,
            "streaming_pack": args.streaming,
            "simd": versions._native.simd_backend() if not cuda and hasattr(versions._native, "simd_backend") else None,
            "switch_backend": backend,
        },
        "workload": {
            "base": args.base or ("tiny-random-llama" if args.tiny_hf else "tiny-random-causal"),
            "a": args.a, "b": args.b, "synthetic_deltas": not bool(args.a),
            "architecture": type(base).__name__, "local_files_only": args.local_files_only,
            "projection": next(iter(_projection_kwargs(type(base))), "full"),
            "fresh_kv_cache": not isinstance(base, TinyLM),
            "method_order": args.methods, "reverse_order": args.reverse_order,
            "dtype": args.dtype, "parameters": sum(p.numel() for p in base.parameters()),
            "weight_bytes": sum(p.nbytes for p in base.parameters()),
            "rope_theta": getattr(getattr(base, "config", None), "rope_theta", None),
            "prompt_length": args.prompt_length, "seed": args.seed,
            "warmup_cycles": args.warmup, "measured_cycles": args.repeats,
        },
        "measurement": (
            "Each cycle measures A to B and B to A for each metric, alternating metric order. "
            "Switch waits for its stream. TTFT includes switching, prompt prefill and first "
            "greedy token on host. Input IDs already on device. CUDA peaks are total allocated "
            "bytes measured separately for route setup, preflight, warm switches and TTFT. "
            "Host-staged routes prepare the flat weights and any active pair on CPU before transfer. "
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
    parser.add_argument("--methods", choices=METHODS + ["pair_shared"], nargs="+",
                        help="measure just these methods, default all available")
    parser.add_argument("--cuda-graph", action="store_true",
                        help="also time a verified fixed-shape first-token CUDA graph")
    parser.add_argument("--pair-mode", choices=["exclusive", "shared"], default="exclusive",
                        help="keep only the pair delta on device, or also keep both base deltas")
    parser.add_argument("--reverse-order", action="store_true",
                        help="reverse method and initial metric order for a second control run")
    parser.add_argument("--streaming", action="store_true", help="Two-pass, bounded-scratch packing")
    parser.add_argument("--switch-threads", type=int, default=1, help="Maximum native CPU delta workers")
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
    if args.cuda_graph and args.device != "cuda":
        parser.error("--cuda-graph requires --device cuda")
    if not 1 <= args.switch_threads <= 256:
        parser.error("--switch-threads must be between 1 and 256")
    if args.threads < 1:
        parser.error("threads must be positive")
    if args.methods is None:
        args.methods = METHODS if hasattr(versions.VersionStore, "add_pair") else METHODS[:-1]
    if args.reverse_order:
        args.methods = args.methods[::-1]
    if {"pair", "pair_shared"}.intersection(args.methods) and not hasattr(versions.VersionStore, "prepare_pair"):
        parser.error("the pair benchmark requires mlcodec-versions 0.2.1 or newer")
    if (args.device == "cuda" and ("upload" in args.methods or
            ("pair" in args.methods and args.pair_mode == "exclusive"))
            and not hasattr(versions.VersionStore, "copy_to")):
        parser.error("CPU staging for CUDA requires mlcodec-versions 0.2.2 or newer")
    torch.set_num_threads(args.threads)
    result = compare(args)
    report = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
