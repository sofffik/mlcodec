# MLCodec

Lossless model compression for LLM weights, PyTorch checkpoints, Safetensors and GGUF.
MLCodec also supports robot trajectory compression and scientific floating-point data.
Keep one reference and store the changes in related files. You can also compress a single file independently.

[Quick start](#quick-start) · [Guide](GUIDE.md) · [Benchmarks](benchmarks/README.md) · [Format v1](SPEC.md) · [Commercial licensing](COMMERCIAL.md)

| What are you working on? | Start here |
| --- | --- |
| Model storage | [Safetensors, fine-tunes and PyTorch checkpoints](docs/model-storage.md) · [GGUF repositories](docs/gguf.md) |
| Robotics and scientific data | [LeRobot trajectories](docs/robotics.md) · [Measurements and integer arrays](docs/scientific-data.md) |
| Training and serving experiments | [Optimizer replay, GPU versions and KV cache](docs/experiments.md) |
| Neural network optimisation research | [DSC Core · Dynamic Structural Compression](docs/DSC.md) · [Run the attention example](docs/DSC.md#1-attention-after-one-edit) |

By [Sofia Budman](https://github.com/sofffik). [PolyForm Noncommercial 1.0.0](LICENSE.md).
Commercial use, including internal company use, requires a [written licence](COMMERCIAL.md).

## Quick start

In a new Python environment, install the [PyPI release](https://pypi.org/project/mlcodec/).
Version 0.2.12 builds native libraries from source. Install GCC or Clang on Linux or macOS.
On Windows the build uses Zig.

```bash
python -m pip install mlcodec
```

### Check a file without writing an archive

Run from the directory containing your files. Use the second command if you have a matching base.

```bash
mlcodec check model.safetensors
mlcodec check fine.safetensors -b base.safetensors
```

### Command line

Keep the reference file. A delta cannot restore the original on its own.
Write the restored copy to a separate path so you can compare it with the source.

```bash
mlcodec compress fine.safetensors -b base.safetensors -o fine.fdlt
mlcodec decompress fine.fdlt -b base.safetensors -o restored.safetensors
```

For an independent archive omit `-b` from both commands. Use `--compact` to prioritise size.
For whole-file verification including the header, see [the SHA-256 example](examples/safetensors_exact.py).

### Tensors

This example uses synthetic data. The assertion checks exact reconstruction, including the low bits.

```python
import numpy as np
import mlcodec

base = np.random.default_rng(0).standard_normal(100000).astype("float32")
new = base.copy()
new[::20] += np.float32(0.01)
delta = mlcodec.compress(new, ref=base)
back = mlcodec.decompress(delta, new.dtype, new.shape, ref=base)
assert back.tobytes() == new.tobytes()
print(mlcodec.__version__, new.nbytes, len(delta))
```

### Robot actions and states

On [ALOHA Coffee](docs/robotics.md), 50 independently compressed episodes used 814,879 bytes
with MLCodec and 1,205,469 with Zstd level 19. Each episode restored bit for bit.
This covers the action and state arrays only. See [the script](examples/lerobot_roundtrip.py)
for the comparison with whole-dataset storage.

### Training checkpoints (PyTorch)

Install `python -m pip install "mlcodec[torch]"` and supply your existing training loop, model, optimizer and scratch directory.

```python
import mlcodec

writer = mlcodec.torch_ckpt.TorchCheckpointWriter(ref_dir="/local/scratch")   # each save coded against the previous
for step in range(num_steps):
    train_step()
    if step % 1000 == 0:
        writer.save(f"ckpt_{step}.fdlt", {"model": model.state_dict(),
                                          "optimizer": optimizer.state_dict(),
                                          "step": step})
writer.close()

first = mlcodec.torch_load("ckpt_0.fdlt", map_location="cpu")
second = mlcodec.torch_load("ckpt_1000.fdlt", prev=first, map_location="cpu")
model.load_state_dict(second["model"])
```

PyTorch Lightning and Hugging Face Trainer callbacks: `mlcodec.hooks` (`LightningMLCodecCallback`,
`HuggingFaceMLCodecCallback`).

### Build and test this checkout

The [Python package](mlcodec/), [C sources](src_c/) and [tests](tests/) are in this repository.
Run the following commands at the root with your virtual environment active. The in-place build
allows Python to load the native libraries when importing the local checkout.

On Windows, install Zig in the active environment with `python -m pip install ziglang` before the in-place build.

```bash
python -m pip install ".[bench]"
python build_lib.py
python tests/test_format_frozen.py
python bench.py
```

`bench.py` generates synthetic data by default. For real files run
`python bench.py fine.safetensors --base base.safetensors`. See [benchmarks](benchmarks/README.md)
for setup, limitations and links to the original measurements. See the [test guide](tests/README.md)
for the pytest suite and standalone checks.

## How it works

The codec can predict weights from a base model, changes from a previous training checkpoint,
or quantised GGUF blocks from original weights. It encodes enough information to recover the
original bits. For [measurements](docs/HIDDEN_WHOLE_NUMBERS.md) observed at fixed intervals
it can recover integer levels and store exact corrections for floating-point rounding.
See [architecture](docs/ARCHITECTURE.md) and [API](docs/API.md).

## DSC Core research

Imagine a code editor checking a long file after you change one function. An ordinary prefix
cache keeps the work before the edit. With local attention, the model can also reuse work
farther down the file once the nearby text matches again. If you only append text, keeping
the prefix may already be enough.

[DSC Core](docs/DSC.md) explores this idea in a small [NumPy model](examples/dsc_attention.py).
In a [trained next-byte predictor](docs/DSC.md#trained-next-byte-predictor), rescoring 45 edits
took 1.38 s with local reuse and 4.65 s with prefix caching on one CPU.
See [when it saves time](docs/DSC.md#when-does-reuse-save-time) · [Простыми словами](docs/DSC.ru.md).
DSC Core is separate from the MLCodec API. Its training experiments are preliminary.

## Measured results

These are project measurements. Account for the base file separately when evaluating delta storage.
For a consolidated table of conditions and sources see [the benchmark index](benchmarks/README.md).

### 1. Checkpoint against the previous checkpoint

The pairs of Table 2 of **ULPack** (arXiv 2610.14184), the strongest published lossless checkpoint coder found. ULPack
has no public code, so it was re-implemented from the paper and run on the same runner; the re-implementation lands
0.0016-0.0027 under the paper's own sizes. FM-Delta and ZipNN were run too.

| pairs | mlcodec compact | ULPack (paper) | ULPack (re-implemented, same machine) | FM-Delta | ZipNN |
|---|---|---|---|---|---|
| BLOOM-176B, 10k steps apart (8) | **0.5504** | 0.5705 | 0.5683 | 0.6129 | 0.6197 |
| BLOOM-176B, 5k steps apart (8) | **0.5126** | 0.5267 | 0.5245 | 0.5679 | 0.5880 |
| BLOOM-176B, 1k steps apart (3) | **0.3221** | 0.3255 | 0.3236 | 0.3677 | 0.4483 |
| Amber (LLM360) | **0.4095** | 0.4167 | 0.4147 | 0.4660 | 0.5152 |
| MultiBERTs, 80k → 100k | **0.7820** | 0.7920 | 0.7904 | 0.8116 | 0.8099 |
| Pythia-70m, 100k → 101k | 0.5994 | 0.6012 | **0.5985** | 0.6412 | 0.6756 |

One thread, same runner: mlcodec compact decodes 2.6-3.1x faster than the ULPack re-implementation (126-258 MB/s) and
5-11x faster than FM-Delta (42-66 MB/s).

### 2. Full training checkpoints, optimizer state included

Pythia-70m with AdamW, each checkpoint against the one before: **29.5 %** (1 step apart), 35.6 % (10), 41.5 % (100).
On a click-through model with large embedding tables (Criteo logs), the optimizer rules cut an Adam / AdamW checkpoint
difference by 60-74 % at 1-10 steps and 31-40 % at 100. On dense large-scale pre-training (a 6.9B model) every value
moves every step and the rules find nothing: the optimizer state compresses like a plain difference.

### 3. Fine-tunes against their base

Public fine-tunes as served in bfloat16, stored against their base; share of the fine-tune's own size.

| fine-tune (base) | mlcodec fast | mlcodec compact | ZipNN, also against the base |
|---|---|---|---|
| trantam31 smollm2-360m lr 1e-5 (SmolLM2-360M) | 9.4 % | **6.3 %** | – |
| NuExtract-1.5-tiny (Qwen2.5-0.5B) | 11.6 % | **7.9 %** | – |
| smol-sft-test (SmolLM2-360M) | 19.3 % | **18.3 %** | 31.6 % |
| Qwen2.5-1.5B-Instruct | 28.4 % | **27.4 %** | 40.6 % |
| Qwen2.5-7B-Instruct (Colab) | 31.2 % | **30.1 %** | – |
| SmolLM2-360M-Instruct | 46.1 % | **43.7 %** | 54.4 % |
| Qwen2.5-0.5B-Instruct | 47.1 % | **44.6 %** | 54.9 % |
| models re-trained almost entirely (Qwen2.5-Coder / Math, Sailor2) | 66.5-66.7 % | 66.1-66.4 % | 68.6-69.5 % |

A model listed as a fine-tune but re-trained from scratch has nothing to share with its base; mlcodec then codes it on
its own, with no loss.

### 4. Against ZipNN, every case on one machine

128 cases on one machine: in 88 mlcodec is smaller and ZipNN faster; in 7 ZipNN is smaller — all on one bfloat16 file
on its own, by 0.008-0.012 points (77 KB of 988 MB, less than mlcodec's own code tables). On differences between files
mlcodec is 1-9.5 points smaller. **Decode speed against ZipNN is not settled**: ZipNN's own speed moved 1.6x between
two runs on the same machine type, and in one run it decoded 1.3-2.2x faster than mlcodec's fast profile.

### 5. GGUF repositories

A published quantisation is a deterministic function of the float tensor, the importance matrix and the quantiser
binary. mlcodec re-runs that function and stores what differs. Every file below was rebuilt SHA-256-identical.

| what | result |
|---|---|
| 11 public Hub repositories, 109 GB, the original float weights named as the reference | 14.6 % of raw; Hugging Face Xet (its own tool) 81.3 % |
| seven importance-matrix repositories of three uploaders, 6.5-25.3 GB, original weights and matrix named | 0.03-0.15 % of raw; 882 files byte-identical |
| ggufpacker's own showcase repository (bartowski/Llama-3.2-1B-Instruct-GGUF) and a second one (Qwen2.5-1.5B) | float file kept inside: ggufpacker 11.26 / 9.51 %, mlcodec 12.21 / 10.36 % — **ggufpacker is about 1 point smaller**. Original weights named outside: mlcodec 0.03 %. Rebuild 1.4-1.7x faster than ggufpacker |

What it had to copy to get there: which products the uploader's compiler fused (a 64-bit mask per tensor, found by
search; masks belong to a build, not a compiler), that llama.cpp keeps some levels in unsigned bytes, that the
quantiser read an F16 file, the quantiser's unrounded scale, and the stable tie order of one sort. The idea of storing
a recipe instead of each quantised file was published first by **ggufpacker** (2026-07) and arXiv 2610.19498; what
differs here is that no uploader binary or recorded build is needed, and the float source can stay outside the
archive.

### 6. Hidden whole numbers

Many float tables are really whole numbers times an exact step. `mlcodec.rules` finds the step from the values alone
and rebuilds every float bit for bit.

| data | mlcodec | best other, same data |
|---|---|---|
| Silesia `sao`, the star catalogue OpenZL uses as its showcase | 2,085,613 bytes | OpenZL trained on this very file: 2,210,422; mlcodec decodes 3-15 % faster on 4 of 4 x86 servers, level on ARM |
| ERA5 weather reanalysis, 720 fields | 5.6-5.8 bits a value | the best pcodec setting per field: 8.7-9.5 |
| SDSS survey images, 11 frames | 4.64 bits a pixel, 4.859 with calibration | the archive 8.92; pcodec 10.45 |

[Run the star catalogue comparison](docs/HIDDEN_WHOLE_NUMBERS.md#what-does-the-step-search-itself-save)
to isolate the effect of step recovery on two columns. See [the full measurements](docs/HIDDEN_WHOLE_NUMBERS.md)
for speed and size across datasets. On the catalogue, pcodec decoded faster. The
[FloatMult discussion](https://github.com/pcodec/pcodec/issues/435) explains why finding the step matters.

### 7. Exact checkpoints after every step (experimental, `mlcodec.replay`)

On [sampled GPU captures](https://github.com/sofffik/mlcodec/blob/v0.2.12/research/finish/results/replay_shipped_results.txt) the optimizer step is replayed in C — matching the arithmetic of PyTorch's fused AdamW kernel — and only the
correction against the GPU's real result is stored, with the step's gradient: about 1.1 bytes per parameter per step,
against 6.4-7.1 for a plain difference. Replay bits are identical on Linux x86-64, Linux ARM64, macOS and Windows.

### 8. Many fine-tunes of one base on one GPU (experimental, `mlcodec.versions`)

The base stays on the GPU and a Triton kernel applies each version's changes.
On [NVIDIA L4](https://github.com/sofffik/mlcodec/blob/v0.2.12/research/ckpt-pub/colab/kernel_results.txt),
switching from the base SmolLM2-360M to one of three fine-tunes took 7.9–9.6 ms, compared with
58.6–58.7 ms to upload full weights. The deltas occupied 12.6%, 26.0% and 58.4% of a full copy.
A switch between fine-tunes also requires returning to the base. For end-to-end throughput
and cases with no memory savings see [experiments](docs/experiments.md).

### 9. Reliability

- The format is designed for identical output across platforms. [Round-trip tests](tests/test_roundtrip.py) compare bytes across thread counts.
- Checksums cover decoded data blocks. To verify the entire Safetensors file, including its header, use the [SHA-256 example](examples/safetensors_exact.py).
- The [format compatibility test](tests/test_format_frozen.py) verifies that version-1 files decode and re-encode byte for byte.

---

## Limitations

- Lossless only. For a smaller model at a quality cost, use quantisation.
- A file coded against a previous checkpoint or a base needs that same reference to decode.
- One file on its own is a tie with ZipNN, and ZipNN often decodes faster.
- With the float file kept inside, ggufpacker is about 1 point smaller on its own repositories.
- On dense large-scale pre-training the optimizer state gains little beyond a plain difference.
- GGUF: one uploader's codebook files leave 1-2 % of blocks to a patch list (near-ties in the quantiser's search; cause
  not pinned down). Exact re-quantisation of codebook types runs at 3-10 MB/s.
- The Safetensors header (names, shapes, metadata) has no checksum of its own; `examples/safetensors_exact.py` stores
  the file's SHA-256 next to it.
- Framework hooks for FSDP, DeepSpeed and torch DCP are tested on CPU only.
- Not a serving engine: GPU-side decoders that keep weights compressed while a model runs (DFloat11 and others) solve a
  different problem.

## For coding agents

[AGENTS.md](AGENTS.md) tells coding agents when mlcodec fits a task, the exact commands and the licence rule;
[llms.txt](llms.txt) gives the same in the llms.txt format. Type stubs: [`typing/mlcodec/`](typing/mlcodec).

## Licence

Copyright (c) 2026 Sofia Budman.

- **Free** for personal use, study, research, and noncommercial organisations, under the
  [PolyForm Noncommercial License 1.0.0](LICENSE.md).
- **Commercial use needs a paid licence from the author**, including internal use inside a company and hosted
  services: see [COMMERCIAL.md](COMMERCIAL.md).
- One table in the C sources comes from ggml (MIT); its notice is in [LICENSE.md](LICENSE.md).

If you use mlcodec in published work, please cite it ([CITATION.cff](CITATION.cff)).
Code written with AI coding assistants under the author's direction.
