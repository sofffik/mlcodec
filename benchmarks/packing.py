"""Measure preparation time and Python-traced allocations for the same CPU pair."""
import argparse
import gc
import json
import time
import tracemalloc

import torch

from compare import _models, _bits
from mlcodec_versions import VersionStore


@torch.no_grad()
def measure(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    base, targets, _ = _models(args)
    store = VersionStore(base)
    for name, model in targets.items():
        store.add(name, dict(model.named_parameters()), verify=False, streaming=True)
    report = dict(dtype=args.dtype, values=store.n, results=[])
    for streaming in (False, True):
        gc.collect()
        tracemalloc.start()
        try:
            start = time.perf_counter()
            pair = store.add_pair("a", "b", streaming=streaming)
            elapsed = time.perf_counter() - start
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        store.prepare_pair("a", "b")
        params = dict(store.model.named_parameters())
        for name in ("b", "a"):
            store.use(name, verify=True)
            for key, weight in targets[name].named_parameters():
                if not torch.equal(_bits(params[key]), _bits(weight)):
                    raise AssertionError(f"mismatch in {name} at {key}")
        store.use(None, verify=True)
        store.remove_pair("a", "b")
        report["results"].append(dict(streaming=streaming, pair_bytes=pair["bytes"],
                                      seconds=elapsed, traced_peak_bytes=peak, verified=True))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base")
    parser.add_argument("--a")
    parser.add_argument("--b")
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.set_defaults(seed=17, prompt_length=32, tiny_hf=False, local_files_only=True)
    args = parser.parse_args()
    if any((args.base, args.a, args.b)) and not all((args.base, args.a, args.b)):
        parser.error("use --base, --a, and --b together")
    print(json.dumps(measure(args), indent=2))
