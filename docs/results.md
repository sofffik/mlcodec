# SmolLM2-360M on CPU

## 0.5.0 CPU switching and compact storage

We tested the two [pilot fine-tunes](#reproduce-the-check) with four native
switching threads on a shared AMD EPYC 9V74. Every route matched the
independently loaded weights and final-position logits in the same dtype.
[JSON reports and alternating samples](smollm2-050-cpu.json) include
software versions, workload settings and timings. The results below
cover CPU execution only.

### Alternate the decoders on one working model

The BF16 shortcut used 4-bit codes with 16-bit exceptions. Both kernels
operated on the same packed pair. Each request switched weights, processed
the same 32 input IDs with a fresh KV cache, then selected one greedy token.

| CPU decoder | Switch median (ms) | Prompt and selection median (ms) | First token median (ms) | First token p95 (ms) |
|---|---:|---:|---:|---:|
| 0.4.0 | 545.2 | 296.0 | 870.3 | 1169.8 |
| 0.5.0 | 55.1 | 197.3 | 245.0 | 652.4 |

The median switch took 9.9 times as long with the 0.4.0 decoder.
First-token timing includes the switch. Each column is computed independently,
so medians need not add up. The working weights stayed BF16 throughout.

This controlled run kept the model and 0.5.0 store fixed. We alternated
the two versions of `_switch_cpu` together with their matching compiled
extensions. Both decoders used AVX-512 and four switching threads. PyTorch
also used four threads. Each decoder performed a warmup cycle followed by
16 measured A → B → A cycles. We reversed the order of the two implementations
on each cycle, checked the parameters in both directions before and after
timing, and checked every request's first-token logits.

A separate one-thread scan of pilot A's 361,821,120 weights took a median
of 2,099.6 ms with 0.4.0 and 180.3 ms with the new
[CPU checksum](verification.md#why-the-cpu-scan-uses-less-temporary-memory).
Both sums matched the stored values over five timed scans per implementation.
The switch and first-token timers exclude verification.

### Installed packages and inference threads

Each row below uses 16 measured requests with one warmup round trip at
the start of each of two blocks. These runs used the complete packages
and the [CPU benchmark](cpu.md). Timing starts with input IDs ready and
excludes loading, packing, construction, tokenization and request queues.

| Package and layout | PyTorch threads | Switch median (ms) | Prompt and selection median (ms) | First token median (ms) | First token p95 (ms) |
|---|---:|---:|---:|---:|---:|
| 0.4.0 BF16 regular | 4 | 464.3 | 254.2 | 753.3 | 1,355.6 |
| 0.5.0 BF16 regular | 4 | 59.9 | 262.5 | 362.6 | 3,667.3 |
| 0.5.0 BF16 compact | 4 | 58.5 | 112.9 | 172.2 | 449.5 |
| 0.5.0 FP16 compact | 1 | 59.7 | 1,215.3 | 1,291.3 | 1,574.7 |
| 0.5.0 FP16 compact | 4 | 44.7 | 424.8 | 461.9 | 811.1 |

In the separate regular BF16 runs the median improved, while the 95th
percentile increased. The slow requests spent most of their time in prompt
processing. These small samples came from a shared host. Use the alternating comparison
to evaluate the decoder and a longer run on your own host for tail latency.
Both layouts use the same direct update during repeated A ↔ B requests.
Compact storage reduces retained bytes. It does not change the compute
required to process the prompt.

### Storage on the CPU worker

| Model and packed streams | FP16 (MB) | BF16 (MB) |
|---|---:|---:|
| Two full fine-tunes | 1,447.28 | 1,447.28 |
| One working model, two base deltas and the direct pair | 1,669.53 | 1,184.93 |
| [CompactPair](compact.md) with one retained base delta | 1,337.48 | 1,026.10 |

Both compact runs kept the base ↔ A delta. The worker can switch A ↔ B in
one step. B ↔ base now requires two steps through A. With FP16 this removed
332,053,222 bytes. With BF16 it removed 158,829,718 bytes. The totals count
working weights and packed streams in decimal MB. Construction memory,
reference models, runtime buffers, activations and allocator overhead are
excluded. These figures do not measure peak process RAM or VRAM.

### Reproduce the package runs

Install each wheel with its corresponding native extension. Run the 0.5.0
benchmark script with both packages, using the ordinary BF16 command for
0.4.0. Run the other two commands with 0.5.0.

```sh
set -- --base models/SmolLM2-360M --a models/smollm2-360m-e2-pilot-lr1e-5 \
  --b models/smollm2-360m-e2-pilot-lr5e-5 --switch-threads 4 --warmup 1 --repeats 4
python benchmarks/cpu.py "$@" --threads 4 --dtype bfloat16 --output regular.json
python benchmarks/cpu.py "$@" --threads 4 --dtype bfloat16 --compact --output compact-bf16.json
python benchmarks/cpu.py "$@" --threads 1 4 --dtype float16 --compact --output compact-fp16.json
```

## 0.4.0 paired switching and first token

The two [pilot checkpoints](#reproduce-the-check) contain 361,821,120 FP16
parameters each. We ran the same A ↔ B workload on a shared AMD EPYC 9V74.
Each configuration reproduced the parameter bits and first-token logits
from independently loaded models. [The JSON reports](smollm2-040-cpu.json)
include the selected paths, software versions and measurements.

| Native extension | Switch threads | Switch median (ms) | Switch p95 (ms) | Median through first token (ms) | First token p95 (ms) |
|---|---:|---:|---:|---:|---:|
| 0.3.0 | 1 | 218.02 | 233.67 | 1,423.09 | 1,496.20 |
| 0.4.0 AVX-512 | 1 | 120.76 | 192.42 | 1,280.19 | 1,393.85 |
| 0.4.0 AVX-512 | 4 | 41.51 | 179.89 | 1,313.57 | 1,509.76 |

A single thread reduced median switch time by 45%. Four threads gave the
shortest median switch. The best first-token median came from one thread.
The 32-token prompt still needed a forward pass. Measure both metrics on
your workload before changing the default.

Each row uses eight timings per metric, four round trips after one warmup.
PyTorch used one thread throughout. The 0.4.0 runs used chunked preparation.
Each exclusive pair took 376,992,092 bytes. Preparation was outside both
timers. First-token timing starts at the switch and ends when the first
greedy token reaches the host. Input IDs were ready, and each prefill
started with a fresh KV cache. These small samples illustrate variability.
Use longer runs for capacity planning. All measurements here are on CPU.

### Pair preparation

We measured `add_pair` in 0.4.0 twice on the same CPU store, once per
mode. Both directions matched the reference parameters bit for bit.

| Mode | Traced peak (MiB) | Preparation time (s) | Packed pair (bytes) |
|---|---:|---:|---:|
| Default | 1,050.1 | 4.64 | 376,992,092 |
| `streaming=True` | 371.4 | 5.80 | 376,992,092 |

[Chunked packing](packing.md) reduced the peak tracked by Python
`tracemalloc` by 64.6%. Its second pass took extra preparation time.
The peak includes the newly allocated output. It excludes previously
loaded weights, untracked native allocations and all GPU memory. Measure
process RAM and GPU allocations separately.

### Storage across checkpoints

The [version graph](graph.md) took 9.93 s to build from the prepared store.
It reduced packed edge storage from 568,895,963 to 537,112,697 bytes
(5.59%). Choosing checkpoint A as the common center gave exactly the
same size. This compares multi-level graph edges with the original base
deltas. The exclusive shortcut above uses a separate single-level layout.
The count excludes the working model and build memory. The sequence
A → B → base → B → A → base matched the independent references at all
six stops, including the first-token logits.

### Repeat the comparison

Use the [same public checkpoints](#reproduce-the-check). The scripts
also accept a small synthetic model when the three paths are omitted.

```sh
set -- --base models/SmolLM2-360M --a models/smollm2-360m-e2-pilot-lr1e-5 \
  --b models/smollm2-360m-e2-pilot-lr5e-5
python benchmarks/compare.py "$@" --device cpu --threads 1 --warmup 1 --repeats 4 \
  --methods pair --prompt-length 32 --dtype float16 --local-files-only \
  --streaming --switch-threads 1 --output cpu-one.json
python benchmarks/compare.py "$@" --device cpu --threads 1 --warmup 1 --repeats 4 \
  --methods pair --prompt-length 32 --dtype float16 --local-files-only \
  --streaming --switch-threads 4 --output cpu-four.json
python benchmarks/packing.py "$@"
python benchmarks/graph.py "$@"
```

For the 0.3.0 control run the same comparison script with that package
installed and omit `--streaming` and `--switch-threads`.

## Repeated FP16 switches with the C++ extension

On one CPU thread, applying the single-level pair directly to the working
weights cut median switch latency by a factor of 5.1. Time to first token
fell by 38.5%. Both runs reproduced every parameter bit and the first-token
logits of the independently loaded checkpoints. The shortcut occupied
376,992,092 bytes in both versions.

| Version | Median switch (ms) | Median switch through first token (ms) |
|---|---:|---:|
| 0.2.1 | 1,080.10 | 2,305.12 |
| 0.2.2 | 213.33 | 1,417.84 |

Each median uses eight samples from four A → B → A cycles after a warmup
cycle. Both runs used the same 32 input IDs, FP16 weights, PyTorch 2.10.0
and Transformers 4.57.3 on a shared CPU. These are short local runs.
[Both JSON reports](smollm2-360m-fp16-pair-cpu.json) include the workload
and percentile timings. Use the [CUDA protocol](benchmark.md#measure-an-exclusive-pair)
for GPU latency and peak memory.

Install each version with its matching C++ extension and use the same
[public checkpoints](#reproduce-the-check) for both runs.

```sh
python benchmarks/compare.py --device cpu --threads 1 --warmup 1 --repeats 4 \
  --methods pair --prompt-length 32 --dtype float16 --local-files-only \
  --base models/SmolLM2-360M --a models/smollm2-360m-e2-pilot-lr1e-5 \
  --b models/smollm2-360m-e2-pilot-lr5e-5 --output pair.json
```

## Earlier BF16 comparison

The following measurements used 0.2.0 and the shared shortcut. The precision
and packing policy differ from the FP16 runs above.

**All five routes reproduced the checkpoint weights bit for bit and produced
identical first-token logits.** The two already resident models were fastest to
select. A plain CPU memory copy was faster than decoding these packed deltas.
The precomputed A ↔ B shortcut was the fastest compressed route. It uses extra
storage. These measurements cannot predict whether GPU decoding beats a
transfer from host RAM.

### Latency

| Route | Median switch (ms) | Median switch through first token (ms) |
|---|---:|---:|
| CPU memory copy | 59.027 | 305.61 |
| Via the base | 4,333.891 | 4,468.61 |
| Fused deltas | 3,640.590 | 4,353.85 |
| Select one of two full models | 0.000185 | 241.13 |
| Precomputed pair | 1,569.668 | 1,746.99 |

Each number is the median of **six** measurements from three A → B → A cycles
after one warmup cycle and a correctness check. Switch latency and first-token
latency came from separate runs. The workload used the same 32 input IDs and
greedy decoding. The small sample on a shared CPU is a functional comparison.
The [JSON report](smollm2-360m-cpu.json) includes descriptive p95 values,
environment details and pinned model revisions. Every CUDA memory field is null.

### Storage arithmetic

The model has 361,821,120 BF16 parameters. The numbers below count
weight storage and packed streams in decimal MB. They exclude transient scratch
space, activations, caches, framework memory and benchmark reference models.

| Available weights | Calculation | MB |
|---|---|---:|
| Two full fine-tunes | Two copies, no separate base | 1447.28 |
| Base and two full fine-tunes | Three copies | 2170.93 |
| Working model and both deltas | 723.64 + 91.01 + 158.83 | 973.48 |
| Same model with the pair shortcut | Add 145.02 | 1118.50 |

With both original deltas, the working set is **32.7% smaller than two
full fine-tunes** and can also restore the base. The additional shortcut
trades some of that saving for cheaper repeated transitions. This is
calculated storage. Peak usage depends on the runtime. The plain copy route also needs
a source in host memory.

## Reproduce the check

Use the following public snapshots. Download the top-level `config.json` and
`model.safetensors` for each model into a directory with the corresponding
model name under `models/`.

- [HuggingFaceTB/SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/tree/f8027fd0eaeea54caa13c31d31b9fdc459c38b49)
- [trantam31/smollm2-360m-e2-pilot-lr1e-5](https://huggingface.co/trantam31/smollm2-360m-e2-pilot-lr1e-5/tree/21508b0fe1cd367f5b233303264255f95a77163b)
- [trantam31/smollm2-360m-e2-pilot-lr5e-5](https://huggingface.co/trantam31/smollm2-360m-e2-pilot-lr5e-5/tree/160a3374df471ae9cff7e0d95757afa8c0a07ee3)

Run the following in the standalone package directory after installing
`.[benchmark]` with a working C++ compiler.

```sh
python benchmarks/compare.py --device cpu --threads 1 --warmup 1 --repeats 3 \
  --dtype bfloat16 --local-files-only --base models/SmolLM2-360M \
  --a models/smollm2-360m-e2-pilot-lr1e-5 \
  --b models/smollm2-360m-e2-pilot-lr5e-5 --output results.json
```

See the [comparison protocol](benchmark.md) for GPU settings. The
[separate streaming smoke test](streaming-cpu.json) checks a four-stage
synthetic FP16 network with 16 inputs. CPU execution covers the whole-model
and serial layer paths only. The [Colab notebook](../examples/Colab.ipynb)
also runs the overlap path when attached to a CUDA runtime.
