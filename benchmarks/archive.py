"""Compare incremental traced allocations across releases on the same synthetic archive."""
import argparse
import gc
import hashlib
import inspect
import json
from pathlib import Path
import tempfile
import time
import tracemalloc

import torch
from mlcodec_versions import VersionStore


def model(n):
    m = torch.nn.Module()
    m.w = torch.nn.Parameter(torch.ones(n, dtype=torch.float16), requires_grad=False)
    return m


def measure(fn):
    gc.collect()
    tracemalloc.start()
    try:
        start = time.perf_counter()
        value = fn()
        seconds = time.perf_counter() - start
        retained, peak = tracemalloc.get_traced_memory()
        return value, dict(peak_bytes=peak, retained_bytes=retained, seconds=round(seconds, 4))
    finally:
        tracemalloc.stop()


def check(path, n, versions, limit, last, **options):
    m = model(n)
    restored, metrics = measure(lambda: VersionStore.load(m, path, cache_bytes=limit,
                                                         verify=False, **options))
    restored.use(versions - 1, verify=True)
    assert torch.equal(last.view(torch.int16), m.w.view(torch.int16))
    metrics.update(records=len(restored.versions), packed_bytes=restored.memory_bytes())
    return metrics


def benchmark(n, versions):
    torch.set_num_threads(1)
    torch.manual_seed(123)
    store = VersionStore(model(n), cache_bytes=2 * n)
    for i in range(versions):
        d = torch.randint(-127, 128, (n,), dtype=torch.int16)
        w = (store.model.w.view(torch.int16) + d).view(torch.float16)
        store.add(i, {"w": w}, verify=False)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "trace.mlcv"
        _, save = measure(lambda: store.save(path))
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for buf in iter(lambda: handle.read(1 << 20), b""):
                digest.update(buf)
        data = dict(elements=n, versions=versions, archive_bytes=path.stat().st_size,
                    sha256=digest.hexdigest(), save=save,
                    metric="tracemalloc in bytes, excludes mapped pages and untracked native allocations")
        data["load"] = check(path, n, versions, 2 * n, w)
        if "mapped" in inspect.signature(VersionStore.load).parameters:
            data["mapped"] = check(path, n, versions, 2 * n, w, mapped=True)
            data["selected"] = check(path, n, versions, 2 * n, w, mapped=True, names=[versions - 1])
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elements", type=int, default=2**21)
    parser.add_argument("--versions", type=int, default=32)
    args = parser.parse_args()
    if min(args.elements, args.versions) < 1:
        parser.error("both sizes must be positive")
    print(json.dumps(benchmark(args.elements, args.versions), indent=2))
