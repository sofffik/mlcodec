"""Time a version change plus first forward on an independent stack of MLP layers."""
import argparse
from copy import deepcopy
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from mlcodec_streaming import LayerStreamer
from mlcodec_versions import VersionStore


def checkpoint(base, step):
    state = deepcopy(base.state_dict())
    for t in state.values():
        # Move occasional FP16 values by one representable step toward zero.
        flat = t.flatten()
        flat[::step] = torch.nextafter(flat[::step], torch.zeros_like(flat[::step]))
    return state


def measure(mode, base, states, x, expected, repeats):
    cuda = x.is_cuda
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    model = deepcopy(base).to(x.device)
    store = VersionStore(model) if mode == "whole" else LayerStreamer(model)
    packed = sum(store.add(name, state)["bytes"] for name, state in states.items())

    def invoke(name):
        if mode == "whole":
            store.use(name)
            return model(x)
        return store(name, x, overlap=(mode == "overlap"))

    def sync():
        if cuda:
            torch.cuda.synchronize(x.device)

    # Compile and warm up both directions. Check each parameter independently.
    for name in ("a", "b", "a"):
        y = invoke(name)
        torch.testing.assert_close(y.cpu(), expected[name], atol=0, rtol=0)
        for k, t in model.named_parameters():
            if not torch.equal(t.cpu().view(torch.int16), states[name][k].view(torch.int16)):
                raise AssertionError(f"{mode} {name} changed bits in {k}")
        del y
    sync()
    if cuda:
        torch.cuda.reset_peak_memory_stats(x.device)
    samples = []
    for _ in range(repeats):
        for name in ("b", "a"):
            sync()
            start = time.perf_counter()
            y = invoke(name)
            sync()
            samples.append((time.perf_counter() - start) * 1000)
            torch.testing.assert_close(y.cpu(), expected[name], atol=0, rtol=0)
            del y
    return {
        "p50_ms": float(np.median(samples)),
        "p95_ms": float(np.percentile(samples, 95)),
        "samples": len(samples),
        "packed_bytes": packed,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(x.device) if cuda else None,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"],
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--output", type=Path, help="also write the JSON report to a file")
    args = parser.parse_args()
    if args.layers < 2 or min(args.batch, args.width, args.repeats) < 1:
        parser.error("use at least two layers and positive batch, width and repeats")
    cuda = args.device == "cuda"
    if cuda and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    torch.set_num_threads(1)
    torch.manual_seed(23)
    base = nn.Sequential(*(nn.Sequential(nn.Linear(args.width, args.width), nn.GELU())
                           for _ in range(args.layers))).half().eval()
    states = {"a": checkpoint(base, 17), "b": checkpoint(base, 5)}
    x = torch.randn(args.batch, args.width).half().to(args.device)
    reference = deepcopy(base).to(args.device)
    expected = {}
    for name, state in states.items():
        reference.load_state_dict(state)
        expected[name] = reference(x).cpu()
    del reference
    modes = ["whole", "serial"] + (["overlap"] if cuda else [])
    report = {
        "metric": "switch plus first forward, FP16 synthetic MLP",
        "device": torch.cuda.get_device_name() if cuda else "cpu",
        "torch": torch.__version__,
        "layers": args.layers, "width": args.width, "batch": args.batch,
        "results": {mode: measure(mode, base, states, x, expected, args.repeats) for mode in modes},
    }
    data = json.dumps(report, indent=2)
    print(data)
    if args.output:
        args.output.write_text(data + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
