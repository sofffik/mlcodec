"""Compare offline batch order on a synthetic CPU layer with a tight delta cache."""
import argparse
import json
import statistics
from time import perf_counter_ns

import torch

from mlcodec_batching import VersionBatcher
from mlcodec_versions import VersionStore, _native


@torch.inference_mode()
def measure(repeats):
    torch.set_num_threads(1)
    torch.manual_seed(19)
    layer = torch.nn.Linear(1024, 512, bias=False, dtype=torch.float16).eval()
    layer.weight.fill_(1)
    store = VersionStore(layer, cache_bytes=295_000)
    inputs = torch.randn(32, 1024, dtype=torch.float16)
    expected = torch.empty(32, 512, dtype=torch.float16)
    jobs = [(name, i) for i, name in enumerate("ABCD" * 8)]
    for i, name in enumerate("ABCD"):
        weight = layer.weight.clone()
        weight.view(torch.int16).add_(i + 1)
        store.add(name, {"weight": weight})
        expected[i::4] = torch.nn.functional.linear(inputs[i::4].contiguous(), weight)
    store.add_pair("A", "C")
    store.add_pair("B", "D")

    def infer(model, indices):
        return model(inputs[indices])

    policies = ("arrival", "pairs")
    workers = {p: VersionBatcher(store, infer, route_policy=p) for p in policies}
    times = {p: [] for p in policies}
    results = {}
    for cycle in range(repeats + 2):
        for policy in policies if cycle % 2 == 0 else reversed(policies):
            store.use("A")
            before = store.cache_info()
            start = perf_counter_ns()
            outputs = workers[policy].run(jobs)
            elapsed = (perf_counter_ns() - start) / 1e6
            if not torch.equal(torch.stack(outputs), expected) or store.current != "D":
                raise AssertionError(f"{policy} changed the outputs or final version")
            after = store.cache_info()
            if cycle >= 2:
                times[policy].append(elapsed)
                results[policy] = {key: after[key] - before[key]
                                   for key in ("pair_switches", "via_base", "evictions", "misses")}
    for policy in policies:
        results[policy]["median_ms"] = statistics.median(times[policy])
    return dict(verified=True, requests=len(jobs), samples=repeats, torch=torch.__version__,
                simd=_native.simd_backend() if hasattr(_native, "simd_backend") else None,
                cache_bytes=store.cache_bytes, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    print(json.dumps(measure(args.repeats), indent=2))
