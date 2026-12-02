# mlcodec

**Lossless compression built for machine-learning models.**
mlcodec makes model files, training checkpoints and fine-tunes smaller, and gives back every bit exactly as it was:
lossless in the sense that FLAC is lossless for audio and FFV1 for video. A restored `.safetensors` file has the same
SHA-256 as the original.

Free for personal, research and noncommercial use. **Any commercial use needs a paid licence from the author**
([details](#licence)).

```bash
pip install mlcodec        # not on PyPI yet: until it is published, ask the author for a wheel
```

New here? [GUIDE.md](GUIDE.md) explains in plain words what it is for, how to use it, what was found and what the
tests prove. The mathematics is in [docs/MATH.md](docs/MATH.md); every result with its evidence in
[docs/RESULTS.md](docs/RESULTS.md). The research beyond the codec (DSC Core) is in [docs/DSC.md](docs/DSC.md).

### Where it stands (measured)

Eight BF16 Safetensors models from Hugging Face, 0.7-3.1 GB each (Qwen2.5-0.5B and -1.5B with their Instruct versions,
SmolLM2-360M and -Instruct, NuExtract-1.5-tiny, YarnGPT2), each file compressed on its own, one thread, AMD EPYC 7763
GitHub runner. Ranges run over the eight files; every round trip was checked bit for bit.
Source: benchmark round 58b, `research/ckpt-pub/results/r58b_result-ubuntu-latest.txt` on the development branch.

| Codec | Size, % of raw (lower is better) | Encode MB/s | Decode MB/s |
|---|---|---|---|
| **mlcodec compact** (`--compact`) | **65.1-66.4** | 366-382 | 563-766 |
| **mlcodec fast** (default) | 65.3-66.6 | **351-1122** | 569-1680 |
| ZipNN | 65.5-66.6 | 301-380 | 1262-1302 |
| zstd -19 | 74.5-76.3 | 2.4-2.5 | 384-392 |
| Hugging Face Xet (BG4-LZ4 chunks) | 84.5-86.8 | 452-462 | 904-922 |

How to read it: compact is smaller than ZipNN on all eight files (by 0.2-0.4 points); fast ties ZipNN on size (within
0.01 points; 0.17 smaller on YarnGPT2) and encodes 1.0-3.0x faster on all eight. **ZipNN decodes faster on three of
the eight** (the two 3.1 GB Qwen2.5-1.5B files: 569-579 vs 1292-1295 MB/s; YarnGPT2: 1198 vs 1302 MB/s); mlcodec
fast decodes faster on the other five. A single file has little redundancy for any lossless coder: the large gains
come from coding against a reference, below.

| Against a reference (measured) | mlcodec | Best other |
|---|---|---|
| Training checkpoint vs the previous one, 6 published pairs | smaller on all 6 ([section 1](#1-checkpoint-against-the-previous-checkpoint-the-reference-benchmark)) | ULPack (paper figures), ZipNN |
| True fine-tunes vs their base, BF16 | 6.3-46.9% of the fine-tune ([section 3](#3-fine-tunes-against-their-base-model)) | ZipNN 31.6-54.9% where run |
| GGUF repository, every quant vs one reference: Qwen/Qwen2.5-0.5B-Instruct-GGUF (9 files, 5.37 GB) | **18.6%** of the repo | Xet 99.0-99.9% on GGUF files |
| GGUF repository: bartowski/Llama-3.2-1B-Instruct-GGUF (18 files, 17.16 GB) | **29.3%** of the repo | Xet 99.0-99.9% on GGUF files |

GGUF rows: experimental repo mode (`mlcodec.gguf_repo`, Python), measured 2026-12-01 on a Colab CPU machine, 33 of 33
rebuilt files SHA-256-identical to the originals; packing runs at only 10-17 MB/s (see [Limitations](#limitations)).
The Xet figure is BG4-LZ4 on seven other GGUF files (676-4921 MB, round 58b), not on these repos.

### Check it on your own files

```bash
python bench.py model.safetensors                            # or: make bench MODEL=model.safetensors
python bench.py fine.safetensors --base base.safetensors     # a fine-tune against its base
python bench.py                                              # 32 MB synthetic smoke test, no download
```

[`bench.py`](bench.py) prints the table above for your file on your machine (mlcodec fast and compact, plus zstd -19
and ZipNN when installed), checks every round trip bit for bit and the restored file by SHA-256. It is plain Python:
Windows, Linux and macOS, no `make` needed.

Bit-exactness is tested in [`tests/test_safetensors_sha256.py`](tests/test_safetensors_sha256.py): all 65,536 bit
patterns as BF16 and as F16 (NaN payloads, subnormals, ±0, ±inf), random F32 bits, tensors of 1 to 2^20+3 values,
empty and 0-d tensors, integer, BOOL, F64 and FP8 tensors, header metadata and padding, a fine-tune against a base
with missing, reshaped and differently typed tensors; damaged tensor data or a wrong base must raise. 62 cases pass, 2
are known limitations (FP8 into a `state_dict`, and a damaged Safetensors header that only the SHA-256 file catches;
see [Limitations](#limitations)). [`examples/safetensors_exact.py`](examples/safetensors_exact.py)
is the 88-line wrapper they exercise: pack a checkpoint, unpack it to a `state_dict`, verify SHA-256.

---

## Why

Models are stored in a way that general-purpose compressors handle poorly:

- **Training writes the same model again and again.** A run saves a checkpoint every few hundred steps, and each
  one is as large as the model plus its optimizer state, about 3x the model for Adam. Hundreds of them fill disks
  and slow down uploads.
- **Fine-tunes are mostly their base model.** Hub repositories hold thousands of fine-tunes, each downloaded and
  stored in full, although most of their numbers moved only slightly from the base they came from.
- **zip, zstd and xz see bytes, not numbers.** They cannot tell that two floating-point values are neighbours.

mlcodec reads the tensors as numbers. It stores a checkpoint as its change from the previous checkpoint and a
fine-tune as its change from the base model, and it decodes everything back **bit for bit**: no quantisation, no
change in model quality, ever.

## What you can do with it

| Task | How | Result (measured, see below) |
|---|---|---|
| Keep many training checkpoints | each one is coded against the previous one | smaller than every published lossless method we could compare with |
| Store or ship fine-tunes | each one is coded against its base model | true fine-tunes take **6-47%** of their size (median about 24%) |
| Compress a model on its own | weights alone | about 66% (bfloat16) and 83% (float32), slightly smaller than ZipNN |
| Save checkpoints with little RAM | the previous checkpoint is kept on local disk, not in memory | memory held between saves: 1.18x the checkpoint → 0.02x |
| Choose between size and speed | `fast`, `compact`, or `auto` for your storage speed | auto stays within 2% of the better choice |

All formats are lossless. Restored tensors, and restored `.safetensors` files, are identical byte for byte.

## Quick start

### Command line

```bash
# a fine-tune stored against its base model
mlcodec compress fine.safetensors -b base.safetensors -o fine.fdlt
mlcodec decompress fine.fdlt -b base.safetensors -o fine.safetensors     # the identical file back

# a model on its own
mlcodec compress model.safetensors -o model.fdlt

# try it first: compress, decompress, compare, print size and speed; writes nothing
mlcodec check fine.safetensors -b base.safetensors

# profiles: default = fast to load; --compact = smallest files; --storage 100 = whatever loads fastest at 100 MB/s
mlcodec compress fine.safetensors -b base.safetensors --storage 100
```

### Training checkpoints (PyTorch)

```python
import mlcodec

writer = mlcodec.torch_ckpt.TorchCheckpointWriter(ref_dir="/local/scratch")   # each save is coded against the previous one
for step in range(num_steps):
    train_step()
    if step % 1000 == 0:
        writer.save(f"ckpt_{step}.fdlt", {"model": model.state_dict(),
                                          "optimizer": optimizer.state_dict(),
                                          "step": step})
writer.close()
```

Loading a checkpoint saved against an earlier one needs that earlier one:

```python
first = mlcodec.torch_load("ckpt_0.fdlt", map_location="cpu")
second = mlcodec.torch_load("ckpt_1000.fdlt", prev=first, map_location="cpu")
model.load_state_dict(second["model"])
```

Give `map_location` (`"cpu"`, `"cuda"`, ...) to get PyTorch tensors back. Without it, float32, float16 and integer
tensors come back as NumPy arrays (bfloat16 as PyTorch tensors), with the same bytes.

PyTorch Lightning and Hugging Face Trainer callbacks are in `mlcodec.hooks`
(`LightningMLCodecCallback`, `HuggingFaceMLCodecCallback`).

### Tensors

```python
import numpy as np, mlcodec

old = np.random.default_rng(0).standard_normal(1_000_000).astype(np.float32)
new = (old * np.float32(0.999)).astype(np.float32)

blob = mlcodec.compress(new, ref=old)                       # NumPy arrays or PyTorch tensors
back = mlcodec.decompress(blob, new.dtype, new.shape, ref=old)
assert back.tobytes() == new.tobytes()
```

`compress` takes float32, float16 and bfloat16 tensors (other types raise `TypeError`). In files, integer and boolean
tensors are kept as they are in Safetensors files and coded losslessly in PyTorch checkpoints.

---

## Measured results

Unless noted, every number below was measured on GitHub-hosted Linux runners (x86-64 AMD EPYC, 4 threads), with
public models downloaded from Hugging Face. Every file was decoded and compared byte for byte.
Sizes are the compressed size as a share of the original. **Lower is better.**

### 1. Checkpoint against the previous checkpoint: the reference benchmark

These are the pairs of Table 2 of **ULPack** (arXiv 2610.14184, October 2026), the strongest published lossless
method we found. Same repositories, same steps, same pairs.

| Dataset (pairs) | mlcodec compact | mlcodec fast | ULPack (paper) | FM-Delta (paper) | ZipNN (measured) |
|---|---|---|---|---|---|
| BLOOM-176B, 10k steps apart (8) | **0.5504** | 0.5861 | 0.5705 | 0.6130 | 0.6197 |
| BLOOM-176B, 5k steps apart (8) | **0.5126** | 0.5457 | 0.5267 | 0.5679 | 0.5880 |
| BLOOM-176B, 1k steps apart (3) | **0.3221** | 0.3342 | 0.3255 | 0.3677 | 0.4483 |
| Amber (LLM360) | **0.4095** | 0.4351 | 0.4167 | 0.4660 | 0.5152 |
| MultiBERTs, 80k → 100k | **0.7820** | 0.8003 | 0.7920 | 0.8116 | 0.8099 |
| Pythia-70m, 100k → 101k | **0.5994** | 0.6080 | 0.6012 | 0.6412 | 0.6756 |

Pythia-70m checkpoints hold 16-bit values; its row, like the paper's, is relative to that 16-bit size. Stored as a
float32 Safetensors file, the same pair is 30.41% (fast) / 29.98% (compact) of the file (measured 2026-12-02, Windows
laptop, SHA-256 of the restored file identical).

Speed, one thread, the eight BLOOM 10k pairs: mlcodec decodes at **339 MB/s** (compact) and **625 MB/s** (fast),
encodes at 257 / 161 MB/s. The ULPack paper reports 38.9 MB/s decode and 43.2 MB/s encode on its own machine
(Xeon 8358). That is a different machine; ULPack's code is not public, so no same-hardware run was possible.

### 2. A full training checkpoint, including the optimizer state

Pythia-70m trained with AdamW, a checkpoint stored against the one before it (weights, both Adam moments, metadata):

| Steps between the two checkpoints | 1 | 10 | 100 |
|---|---|---|---|
| mlcodec | **29.5%** | **35.6%** | **41.5%** |

Part of this gain comes from parameters that got no gradient in that interval (for example unused rows of the
embedding table). On dense large-scale pre-training (a 6.9B model, DeepSpeed ZeRO shards) every value moves every
step, and the optimizer state then compresses about like a plain difference: 69.8% of its size at 9 steps apart.

### 3. Fine-tunes against their base model

Public fine-tunes, as served in bfloat16, stored against their base. Share of the fine-tune's own size.

| Fine-tune (base) | mlcodec fast | mlcodec compact | ZipNN, also against the base |
|---|---|---|---|
| trantam31 smollm2-360m lr 1e-5 (SmolLM2-360M) | 9.4% | **6.3%** | – |
| NuExtract-1.5-tiny (Qwen2.5-0.5B) | 11.6% | **7.9%** | – |
| trantam31 smollm2-360m lr 5e-5 (SmolLM2-360M) | 16.3% | **14.4%** | – |
| smol-sft-test (SmolLM2-360M) | 19.3% | **18.3%** | 31.6% |
| trantam31 smollm2-360m lr 1e-4 (SmolLM2-360M) | 20.2% | **19.1%** | – |
| Qwen2.5-1.5B-Instruct | 28.4% | **27.4%** | 40.6% |
| Qwen2.5-7B-Instruct (measured on a Colab machine) | 31.2% | **30.1%** | – |
| SmolLM2-360M-WikiSQL (stored as float32) | 35.1% | **33.7%** | – |
| YarnGPT2 (SmolLM2-360M, 14% new tensors) | 44.0% | **39.5%** | 48.8% |
| SmolLM2-360M-Instruct | 46.1% | **43.7%** | 54.4% |
| Qwen2.5-0.5B-Instruct | 47.1% | **44.6%** | 54.9% |
| Qwen2.5-7B-Instruct-1M (Colab) | 49.5% | **46.9%** | – |
| Qwen2.5-Coder / Math (0.5B, 1.5B, 7B), Sailor2 | 66.5-66.7% | 66.1-66.4% | 68.6-69.5% |

The last row are models listed as fine-tunes that were in fact re-trained almost entirely: there is nothing to
share with the base, and mlcodec falls back to compressing them on their own (no loss). A re-upload identical to
its base takes 0%.

### 4. Weights on their own

| Model | mlcodec | ZipNN |
|---|---|---|
| OLMo-2 7B, float32 (400 MB part) | 83.0% | 83.2% |
| Pythia-70m, float32 holding 16-bit values | 41.9% | 42.2% |
| Pythia-70m, float16 | 83.7% | 83.8% |
| bfloat16 models, the 9 where both were run (median) | 66.5% | 67.2% |

Weights alone have little redundancy left for any lossless coder; the large gains above come from coding against a
reference.

### 5. Speed

4 threads (AMD EPYC 9V45), real fine-tunes against their base, bfloat16:

| Profile | Decode |
|---|---|
| fast | 3.0-3.5 GB/s |
| compact | about 1.3 GB/s |

One thread, the ULPack pairs (section 1): decode 625 MB/s fast, 339 MB/s compact; encode 161 / 257 MB/s.

### 6. The `auto` profile

`level="auto:<MB/s>"` (or `--storage <MB/s>`) picks, per block, whichever profile loads faster from storage of that
speed. Measured load time = read time at that speed + measured decode time, against the better of the two fixed
profiles:

| Storage speed | 25 MB/s | 100 MB/s | 400 MB/s | 1600 MB/s |
|---|---|---|---|---|
| auto / best fixed profile, worst of 7 cases | 1.001 | 1.000 | 1.002 | 1.019 |

At slow storage auto takes the smaller encoding (a light fine-tune loads in 2.37 s instead of 2.91 s with the fast
profile at 25 MB/s); at fast storage it takes the faster one.

### 7. Memory while saving checkpoints

0.24 GB checkpoint (weights + two Adam moments), the process's own memory (Windows laptop):

| | held between saves | peak during a save |
|---|---|---|
| reference kept in memory | 1.18x the checkpoint | 2.02x |
| reference on local disk (`ref_dir=`) | **0.02x** | **0.83x** |

### 8. Many fine-tunes of one base on one GPU (experimental: `mlcodec.versions`)

The base stays on the card; every other version is kept as a compact difference that the card turns back into the
exact weights. `mlcodec.versions.VersionStore` needs PyTorch, and uses a Triton kernel on CUDA (plain tensor
arithmetic otherwise). It is not exported from the top-level package and its file format is not frozen. Bit-exact both
ways, measured on Colab GPUs:

| Base, card | Full copies that fit beside the base | Versions that fit instead |
|---|---|---|
| SmolLM2-360M, T4 16 GB | 19 | 33 (heaviest fine-tune) to 158 (lightest) |
| Qwen2.5-0.5B, T4 16 GB | 14 | 23 to 81 |
| Qwen2.5-1.5B, T4 16 GB | 3 | 10 |
| Qwen2.5-7B-Instruct, L4 24 GB | – | one version = 40.9% of a full copy |

Switching speed depends on the path. With the Triton kernel (L4, SmolLM2-360M versions) a switch took 7.9-9.7 ms,
against 58.7 ms to upload a full copy from pinned memory. The 7B row was measured before the kernel, with plain
tensor arithmetic: 2.8 s to switch, against 1.3 s to upload a full copy. 7B has not been re-measured with the kernel.

### 9. Reliability

- Same bytes on Linux x86-64, Linux ARM64, macOS ARM64 and Windows x86-64, for any thread count.
- Every block carries a 64-bit checksum of its decoded values: damaged tensor data, or loading against the wrong
  base, is reported as an error, never returned as numbers. The stored Safetensors header is not covered (see
  [Limitations](#limitations)).
- Each release: address, undefined-behaviour and thread sanitizers (128 runs of 700 deliberately damaged inputs,
  390 edge-size runs, 36 multi-threaded runs, all clean) and 9 test suites on four operating systems.

---

## Limitations

- Lossless only. If you want a smaller model and accept a quality change, use quantisation instead.
- A file coded against a previous checkpoint or a base needs that same reference to be decoded.
- On dense pre-training of large models, the optimizer state gains little beyond a plain difference (section 2).
- **Decode speed:** on one thread, ZipNN decodes BF16 files faster on three of eight models (first table).
- **A single quantised file** (GGUF, int4 / int8) is not a target: any lossless coder leaves 93-97% of it (computed
  from per-field entropy, round 59b). The GGUF gain comes only from storing a repository's files against each other.
- **GGUF repo mode is slow:** it packs at 10-17 MB/s and rebuilds at 15-19 MB/s (Python, Colab CPU, measured), so a
  17 GB repository takes about half an hour to pack. It needs the `gguf` and `zstandard` packages, which are not
  declared for it (`zstandard` only in the `bench` and `all` extras).
- **GGUF types:** the 29.3% bartowski figure was measured while ggml types 31-33 (`Q4_0_4_4`, `Q4_0_4_8`,
  `Q4_0_8_8`) were rejected by the parser and stored whole (2.2 GB at 94%) and `IQ3_S` had no predictor. Both are
  built and tested in the current code (2026-12-01); their effect on that repository has not been re-measured
  (without them the repo would be about 17-18%, computed by subtracting their bytes). Types with no predictor:
  `IQ1_S`, `IQ1_M`, `IQ2_*`, `IQ3_XXS`, `TQ1_0`, `TQ2_0`, `MXFP4`, `NVFP4`, `Q1_0` (stored with zstd).
- **FP8 Safetensors tensors** (`F8_E4M3`, `F8_E5M2`) are restored exactly by `decompress_file`, but
  `mlcodec.load_file` (unpacking into a `state_dict`) raises `KeyError` on them in 0.2.11 (tested).
- **Integer and boolean tensors** are stored as they are in Safetensors files. In PyTorch checkpoints the released
  0.2.11 codes them but loses to lzma. A native integer coder (`mlcodec.ints`, on the development branch, not yet
  released) beats lzma on the tensors tested: int64 token ids 19.6 % vs 22.4 %, int32 ids 39.2 % vs 44.4 %, a 0/1
  mask 3.1 % vs 3.7 % (measured on synthetic values on one laptop; real token-id text not measured).
- **The `.fdlt` file does not protect the Safetensors header.** Tensor data has a checksum on every block, but the
  stored header (tensor names, shapes, metadata) has none, and the original file's SHA-256 is not stored. A damaged
  header byte gives a different file without an error (tested). [`examples/safetensors_exact.py`](examples/safetensors_exact.py)
  writes the SHA-256 next to the file, and its `verify` catches it.
- Framework hooks (FSDP, DeepSpeed, torch DCP) are tested on CPU / gloo only; GPU / NCCL runs are not validated.
- **Not a serving engine:** there is no vLLM integration, and the package has not been compared with GPU-side lossless
  weight decoders that keep weights compressed while a model runs (Cloudflare's Unweight, DFloat11). Those solve
  a different problem: memory during inference, not storage and transfer.
- The file format is not frozen yet.

## For coding agents

[AGENTS.md](AGENTS.md), the same text as [CLAUDE.md](CLAUDE.md) and [GEMINI.md](GEMINI.md), tells coding agents
when mlcodec fits a task, the exact commands, and the licence rule. [llms.txt](llms.txt) gives the same in the
llms.txt format, and [llms-full.txt](llms-full.txt) holds all of this documentation in one file.

Type hints: [`typing/mlcodec/`](typing/mlcodec) has `py.typed` and `.pyi` stubs for the public API (checked with
`mypy --strict`; [`tests/test_stubs.py`](tests/test_stubs.py) checks them against the installed package's real
signatures).

## Licence

Copyright (c) 2026 Sofia Budman.

- **Free** for personal use, study, research, and for noncommercial organisations (schools, universities,
  charities, public bodies), under the [PolyForm Noncommercial License 1.0.0](LICENSE.md).
- **Any commercial use needs a written, paid licence from the author**, including internal use inside a company
  and hosted services: see [COMMERCIAL.md](COMMERCIAL.md).
- Keep the copyright notice in every copy you pass on. One table in the C sources comes from ggml (MIT); its notice
  is in [LICENSE.md](LICENSE.md).

If you use mlcodec in published work, please cite it ([CITATION.cff](CITATION.cff)).
