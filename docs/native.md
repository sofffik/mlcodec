# Native CPU pair switching

Install the package with a C++ compiler to enable native packing and decoding.
The extension detects supported instructions at runtime. Keep the default
compiler target when distributing a wheel to other machines.

```python
import torch
from mlcodec_versions import VersionStore

model = torch.nn.Linear(2048, 2048, bias=False, dtype=torch.float16).eval()
store = VersionStore(model, cpu_threads=4)
for name, stride in [("a", 53), ("b", 67)]:
    weight = model.weight.detach().clone()
    weight.view(torch.int16).flatten()[::stride] += 1
    store.add(name, {"weight": weight})
store.add_pair("a", "b")
store.prepare_pair("a", "b")
store.use("b", verify=True)
store.use("a", verify=True)
```

`cpu_threads` is a per-store worker limit from 1 to 256. The default is 1.
It applies to native single-level updates with 1-, 2-, 4- or 8-bit codes,
including the two directions of a direct pair. No PyTorch thread setting
changes. For large restores, pass the same option to `VersionStore.load`.
Use fewer workers for small models or many independent CPU workers.

## What the extension does

- AVX2 and AVX-512 accelerate the 1- and 8-bit paths. The AVX-512 variant
  needs AVX-512F, BW and VBMI2 for masked expansion of 16-bit exceptions.
  The AVX2 path uses sign extension and corrects exceptional values inside
  the processed block. For 1-bit codes it walks the set bits of small masks.
- Runtime dispatch is built on x86-64 with supported GCC or Clang versions.
  Other targets use portable C++. If the optional extension is absent, the
  library uses NumPy. The explicit SIMD paths leave the archive unchanged.
- Each native call uses up to one worker per 1,048,576 values, rounded up.
  Workers count escapes in separate block-aligned regions. Once the total
  matches the literal count, prefix offsets assign each worker its own
  literals and output region. Invalid lengths and mismatched escape counts
  fail before modifying the weights.
- Keep a single owner for the model. Finish each batch before switching and
  keep all source buffers immutable while a native call runs.

## Measure the active backend

```sh
python -c "import _mlcodec_versions_native as ext; print(ext.simd_backend())"
python benchmarks/native.py --elements 8388608 --cycles 10 --threads 1 4
```

The script probes available implementations and verifies both directions
against an independent NumPy calculation before timing. Each pair of calls
adds and removes a delta. Every 53rd entry is an exception. Other entries
are zero for the 1-bit case and random integers from −127 to 127 for the
8-bit case. The median includes escape validation and worker startup.
Model construction, packing, inference and device transfers are excluded.

One local run on a shared AMD EPYC 9V74 with GCC 14.2 gave the following
medians in milliseconds over 20 calls. The 0.3.0 control used the same
synthetic inputs and script.

| Implementation | Worker limit | 1 bit | 8 bits |
|---|---:|---:|---:|
| 0.3.0 native | 1 | 17.785 | 3.013 |
| Portable C++ | 1 | 3.367 | 3.199 |
| AVX2 | 1 | 0.856 | 1.151 |
| AVX2 | 4 | 1.411 | 0.632 |
| AVX-512 | 1 | 0.581 | 0.838 |
| AVX-512 | 4 | 0.527 | 0.479 |

Thread overhead can outweigh parallel gains on short calls. Benchmark the
actual pair and request mix when choosing a limit. GPU execution and
first-token latency require separate measurements.
