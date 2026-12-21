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
including both directions of a direct pair. For large restores, pass the
same option to `VersionStore.load`. Use fewer workers for small models or
when multiple inference processes share a host.

PyTorch controls its own computation threads. Tune that count separately
with `torch.set_num_threads` at process startup. The [comparison benchmark](benchmark.md)
accepts `--threads` for PyTorch and `--switch-threads` for the native update.
Measure the [time to first token](results.md) as well as the switch.

## What the extension does

- Starting with 0.5.0, AVX2 and AVX-512 support 1-, 2-, 4- and 8-bit
  codes for both decoding and direct weight updates. The width describes
  how differences are packed. The live weights retain all 16 bits.
- The CPU processes 32 codes at a time. For 2- and 4-bit codes, a byte
  lookup maps packed fields to signed differences or an escape marker.
  AVX-512F, BW and VBMI2 allow masked expansion of 16-bit exceptions.
  AVX2 corrects individual exceptions within each processed block.
  Both paths finish a partial vector with portable code.
- For one multi-level delta the CPU decodes its exception stream in
  chunks and applies the first level directly to live weights. Each
  chunk runs on a single thread. This keeps intermediate arrays small.
- Runtime dispatch is built on x86-64 with supported GCC or Clang versions.
  Other targets use portable C++. If the optional extension is absent, the
  library uses NumPy. The explicit SIMD paths leave the archive unchanged.
- Each native update uses up to one worker per 1,048,576 values, rounded up.
  Workers count escapes in separate block-aligned regions. Once the total
  matches the literal count, prefix offsets assign each worker its own
  literals and output region. The update validates lengths and escape
  counts before changing weights in that call.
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
are zero at 1 bit and random integers in ±1, ±7 and ±127 at 2, 4 and 8
bits respectively. The median includes escape validation and worker startup.
Model construction, packing, inference and device transfers are excluded.

The original 0.4.0 run on a shared AMD EPYC 9V74 with GCC 14.2 gave
the following medians in milliseconds over 20 calls. The 0.3.0 control
used the same synthetic inputs and script. The current benchmark keeps
the same seeded inputs for the 1- and 8-bit measurements.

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
