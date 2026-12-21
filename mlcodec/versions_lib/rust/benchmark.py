"""Compare end-to-end CPU loading with both validators using one local archive."""
import argparse
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from mlcodec_versions import VersionStore


def base(n):
    model = torch.nn.Module()
    model.w = torch.nn.Parameter(torch.ones(n, dtype=torch.float16))
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elements", type=int, default=2**22)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--verify", action="store_true", help="Include all switches through the base")
    args = parser.parse_args()
    if min(args.elements, args.repeats) < 1:
        parser.error("elements and repeats must be positive")
    torch.set_num_threads(1)
    times = {"python": [], "rust": []}
    with TemporaryDirectory() as directory:
        path = Path(directory) / "versions.mlcv"
        store = VersionStore(base(args.elements))
        for step in (3, 10, 100):
            w = store.model.w.detach().clone().view(torch.int16)
            w[::step] += 1
            w[::1009] -= 173
            store.add(str(step), {"w": w.view(torch.float16)}, verify=False)
        store.save(path)
        del store
        print(f"{args.elements:,} FP16 weights, {path.stat().st_size:,} bytes, verify={args.verify}")
        for trial in range(args.repeats + 1):
            modes = reversed(times) if trial % 2 else iter(times)
            for mode in modes:
                model = base(args.elements)
                start = perf_counter()
                loaded = VersionStore.load(model, path, loader=mode, verify=args.verify)
                ms = 1000 * (perf_counter() - start)
                if trial:
                    times[mode].append(ms)
                assert loaded.loader_backend == mode
                assert list(loaded.versions) == ["3", "10", "100"]
                del loaded, model
    for mode, samples in times.items():
        print(f"{mode}: {statistics.median(samples):.2f} ms, median of {len(samples)} warm runs")


if __name__ == "__main__":
    main()
