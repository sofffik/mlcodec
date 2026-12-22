# Reproduce and interpret MLCodec results

## Run a local comparison

In an activated virtual environment with Python and a C compiler, run the following from the repository root. The explicit build makes native libraries available to the local package that `bench.py` imports.

On Windows, install Zig in the active environment with `python -m pip install ziglang` before the in-place build.

```bash
python -m pip install ".[bench]"
python build_lib.py
python bench.py
```

With no arguments the script generates a synthetic BF16 file. To measure actual storage, replace the filenames below with your Safetensors inputs.

```bash
python bench.py fine.safetensors --threads 1
python bench.py fine.safetensors --base base.safetensors --threads 1
```

[bench.py](../bench.py) checks tensor bytes and the restored file digest. It reports raw float throughput in memory. ZipNN is optional. The Zstd comparator compresses the target alone, even when MLCodec has a reference. Measure an additional reference-aware baseline before generalizing a result.

For a single extra version record the delta size and identify the exact reference. For an independent archive count the base once, all deltas and required metadata. Report the cumulative restore time to the requested version. See [model storage](../docs/model-storage.md) and [GGUF](../docs/gguf.md).

## Evidence by workload

| Workload | Starting point | Scope |
|---|---|---|
| Robotics | [LeRobot example](../examples/lerobot_roundtrip.py) and [walkthrough](../docs/robotics.md) | Separate action and state arrays from video. Compare independent episodes and whole-array storage. |
| Star coordinates | [SAO step recovery](../examples/sao_steps.py) and [comparison](../docs/HIDDEN_WHOLE_NUMBERS.md#what-does-the-step-search-itself-save) | Hold the backend fixed and compare both coordinate columns with step detection disabled and enabled. |
| Numeric fields | [Scientific data](../docs/scientific-data.md) and [results](../docs/HIDDEN_WHOLE_NUMBERS.md) | Compare each field at its original precision. Include any calibration needed at restore. |
| Historical checkpoint tests | [Comparison records](https://github.com/sofffik/mlcodec/tree/v0.2.12/research/finish/results) | Include model, step interval and optimizer state. ULPack comparisons use a project reimplementation or numbers from the paper. |
| GPU switching, replay, KV cache | [Experiment notes and raw logs](../docs/experiments.md) | Switching time, storage and end-to-end throughput answer separate questions. |
| DSC Core research | [CPU timings by edit type](../docs/DSC.md#when-does-reuse-save-time) · [Run the benchmark](bench_dsc_attention.py) | Compare full recomputation, prefix caching and local reuse. Each run checks attention outputs. |
| Trained byte predictor | [Method and results](../docs/DSC.md#trained-next-byte-predictor) · [Training and evaluation](bench_dsc_trained.py) · [Raw timings](dsc_trained.csv) | Measure rescoring a changed file with frozen weights. Compare predicted bytes and their losses with a full pass. |
| Older measurements | [Evidence ledger](../docs/RESULTS.md) and [archived benchmarks](https://github.com/sofffik/mlcodec/tree/v0.2.12/benchmarks) | Some earlier runs have only a summary or derived estimates. Check the evidence column. |

## Record a new result

Include the exact package revision, input revision, operating system, CPU or GPU, thread count, dtype, array layout, baseline versions, flags and measured bytes. Give the command, number of repeats, encode and decode times, peak memory and verification method. State which inputs are external and whether a reader can reproduce the run from public data. Retain failing cases and the original output alongside the report.
