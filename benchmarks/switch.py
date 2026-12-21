"""Measure setup and A -> B against A -> base -> B on identical synthetic weights."""
import argparse
import statistics
import time

import torch
import mlcodec_versions as versions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--elements", type=int, default=2**23)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if min(args.elements, args.repeats) < 1:
        parser.error("elements and repeats must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("no CUDA device available")
    cuda = args.device == "cuda"
    if not cuda:
        torch.set_num_threads(1)

    def sync():
        if cuda:
            torch.cuda.synchronize()

    def measure(fn):
        fn()  # Warm up compilation and allocation outside the samples.
        times = []
        for _ in range(args.repeats):
            sync()
            start = time.perf_counter()
            fn()
            sync()
            times.append(1000 * (time.perf_counter() - start))
        return statistics.median(times)

    torch.manual_seed(17)
    model = torch.nn.Embedding(1, args.elements, dtype=torch.float16)
    base = model.weight.detach().clone()
    a, b = base.clone(), base.clone()
    # A sparse and a denser fine-tune, including outliers in the escape streams.
    for t, step in ((a, 20), (b, 3)):
        t.view(torch.int16)[:, ::step] += 1
        t.view(torch.int16)[:, ::997] -= 513
    store = versions.VersionStore(model.to(args.device))
    backend = "Triton" if cuda and versions._kernels() else "PyTorch"
    if not cuda and hasattr(versions._native, "decode"):
        backend = "C++/NumPy"
    elif not cuda:
        backend = "NumPy"
    print(f"{args.elements:,} FP16 values, {args.device}, {backend}, median of {args.repeats}")
    if cuda:
        print(torch.cuda.get_device_name())

    def build():
        store.add("temporary", {"weight": a}, verify=False)
        del store.versions["temporary"]

    native = versions._native
    try:
        versions._native = None
        print(f"add(A), NumPy, verify=False: {measure(build):.2f} ms")
    finally:
        versions._native = native
    if native:
        print(f"add(A), C++, verify=False: {measure(build):.2f} ms")

    for name, weights in (("A", a), ("B", b)):
        info = store.add(name, {"weight": weights})
        print(f"{name}: {info['ladder']}, {info['share_of_copy']:.1%} of a full copy")

    def cycle(via_base):
        for name in ("B", "A"):
            if via_base:
                store.use(None)
            store.use(name)

    # Compare all bits independently of the store's checksums.
    store.use("A")
    for name, weights in (("B", b), ("A", a), (None, base)):
        store.use(name)
        assert torch.equal(model.weight.detach().view(torch.int16).cpu(), weights.view(torch.int16))
    store.use("A")
    for via_base, label in ((True, "via base"), (False, "direct")):
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        ms = measure(lambda: cycle(via_base)) / 2
        print(f"{label}: {ms:.3f} ms per switch")
        if cuda:
            print(f"  peak allocated: {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
