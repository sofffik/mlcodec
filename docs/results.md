# SmolLM2-360M on CPU

These historical measurements used 0.2.0 and the shared shortcut. See the
[0.2.1 comparison](benchmark.md#measure-an-exclusive-pair) for the current defaults.

**All five routes reproduced the checkpoint weights bit for bit and produced
identical first-token logits.** The two already resident models were fastest to
select. A plain CPU memory copy was faster than decoding these packed deltas.
The precomputed A ↔ B shortcut was the fastest compressed route. It uses extra
storage. These measurements cannot predict whether GPU decoding beats a
transfer from host RAM.

## Latency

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

## Storage arithmetic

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
