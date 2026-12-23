# mlcodec in plain words

What it is, what it is for, how to use it, what was found, and what the tests prove. No mathematics here: the
mathematics is in [docs/MATH.md](docs/MATH.md), the measurements are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

Every number on this page was **measured** (a real file was compressed, decompressed and compared bit for bit)
unless it says **computed** (worked out from the data without running a coder).

---

## 1. What it is

mlcodec makes the files of machine-learning models smaller and gives every bit back exactly. Nothing is rounded,
nothing is approximated: a restored file has the same SHA-256 fingerprint as the original, so a model restored from
mlcodec behaves exactly like the original model.

It works on the numbers inside the files (the weights, the optimizer state), not on raw bytes the way zip or zstd
do. That is why it can see that two numbers are neighbours, or that a whole file is "the previous file plus a small
change".

## 2. What it is for

| You have | mlcodec stores | You keep |
|---|---|---|
| Many training checkpoints of one run | each checkpoint as its change from the previous one | 32-78% of each checkpoint with `--compact`, depending on how far apart they are |
| Fine-tunes of a base model | each fine-tune as its change from the base | median 39% of 20 public models, from 0 to 67% |
| A repository of GGUF quants of one model | every quant as a recipe that repeats llama.cpp's quantiser on the original weights | 14.6% of 11 public repositories; 0.03-0.15% when the importance matrix is there too. Without the original weights: 18.6% and 29.3% of two repositories |
| One model file alone | the weights, coded as numbers | about 66% (bfloat16), 83% (float32) |
| Too little RAM while saving checkpoints | the previous checkpoint on local disk instead of in memory | memory held between saves: 0.02x of a checkpoint instead of 1.18x |

**It is not for:** making a model smaller by changing it (that is quantisation, and it changes the model's
answers); making inference faster; a single quantised file on its own (any lossless coder leaves 93-97% of it).

## 3. The one idea behind it

Model files are not random. A fine-tune is its base model plus small changes. The next checkpoint is the previous
one plus one stretch of training. A Q4 quant of a model is a rounded version of the same weights that the F16 file
holds.

So mlcodec does one thing everywhere: **find the rule that produced the numbers, store the rule and the small
remainder.** Examples, all in the package:

- **Fine-tune against its base:** store only how far each weight moved.
- **Checkpoint against the previous one:** most weights moved by a tiny amount; store the movement.
- **The optimizer's own rule:** during training with AdamW, weights that received no gradient are all multiplied by
  the same number at every step. mlcodec recognises that and rebuilds those weights exactly from the rule, so they
  cost almost nothing (100% of 11.2 million such weights reproduced exactly).
- **Replaying one training step:** for a checkpoint one step after another, mlcodec can redo the optimizer's
  arithmetic itself and store only the correction: about 1.1 bytes per parameter for each step.
- **GGUF quants:** mlcodec repeats llama.cpp's quantiser on the original weights, or on the finest file it has, and
  stores only what differs. With the original weights and the importance matrix almost nothing is left.

Where no such rule exists (one bfloat16 model file on its own), every lossless coder ends at about the same size:
mlcodec 65-66%, ZipNN 65-67%. The large savings always come from a second, related file.

## 4. How to use it

### Install

```bash
pip install mlcodec            # ready packages for Linux, macOS and Windows; elsewhere pip compiles the C libraries (clang or gcc)
pip install "mlcodec[torch]"   # for PyTorch checkpoints
pip install "mlcodec[gguf]"    # for GGUF files
```

### A fine-tune, from the command line

```bash
mlcodec compress fine.safetensors -b base.safetensors -o fine.fdlt          # store the fine-tune against its base
mlcodec decompress fine.fdlt -b base.safetensors -o restored.safetensors        # the identical file back
mlcodec check fine.safetensors -b base.safetensors                          # try it: size and speed, writes nothing
```

Without `-b` a model is compressed on its own. Add `--compact` for the smallest files, or `--storage 100` to let
mlcodec choose, block by block, whatever loads fastest from storage that reads 100 MB/s.

### Training checkpoints, in Python

```python
import mlcodec

writer = mlcodec.torch_ckpt.TorchCheckpointWriter(ref_dir="/local/scratch")   # previous checkpoint kept on disk
writer.save("ckpt_1000.fdlt", {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": 1000})
writer.close()

first = mlcodec.torch_load("ckpt_0.fdlt", map_location="cpu")
second = mlcodec.torch_load("ckpt_1000.fdlt", prev=first, map_location="cpu")   # needs the checkpoint before it
```

Give `map_location` to get PyTorch tensors back; without it, most tensors come back as NumPy arrays with the same
bytes. Callbacks for PyTorch Lightning and the Hugging Face Trainer are in `mlcodec.hooks`.

### A GGUF repository

```bash
mlcodec gguf-pack repo.fdlg *.gguf --external original.safetensors       # add --imatrix imatrix.dat if you have it
mlcodec gguf-unpack repo.fdlg out/ --external original.safetensors       # every file back, each checked by its SHA-256
mlcodec gguf-verify model-Q4_K_M.gguf --weights original.safetensors     # was this file made from these weights?
```

You need the same weights again to unpack: they are not in the container. Two quants of Llama-3.2-1B, 1.83 GB, took 131 s to
pack and 26 s to unpack on a cloud machine. First steps, more examples and limits: [docs/gguf](docs/gguf/README.md).

### Checking that a file came back exactly

[`examples/safetensors_exact.py`](examples/safetensors_exact.py) packs a `.safetensors` file, writes its SHA-256
next to the packed file, and checks it on unpacking:

```bash
python examples/safetensors_exact.py pack model.safetensors
python examples/safetensors_exact.py verify model.fdlt
```

### Measuring it on your own file

```bash
python bench.py model.safetensors                          # mlcodec, zstd and ZipNN (when installed) side by side
python bench.py fine.safetensors --base base.safetensors   # a fine-tune against its base
```

## 5. What you get, measured

| Situation | mlcodec | Best other tool we measured |
|---|---|---|
| One bfloat16 model file, 8 models | 65.1-66.6% | ZipNN 65.5-66.6%; zstd -19 74.5-76.3%; Hugging Face Xet 84.5-86.8% |
| Consecutive checkpoints, the 6 pairs of the strongest published method (ULPack) | smaller than published on all 6 | ULPack; re-implemented here it is smaller on 1 of the 6 (Pythia-70m) |
| Fine-tunes against their base, bfloat16 | median 39% of 20 public models, from 0 to 67% | ZipNN 10-13 points larger on the four models compared with `--compact` |
| Full training checkpoint (weights + Adam state), 1 / 10 / 100 steps apart | 29.5 / 35.6 / 41.5% | - |
| 11 GGUF repositories, 109 GB, original weights at hand | 14.6% together: eight at 0.02-3.8%, three at 34, 56 and 79% | Hugging Face Xet 81.3% |
| GGUF repository Qwen2.5-0.5B-Instruct-GGUF (9 files, 5.37 GB), without the original weights | 18.6% of the repository | Xet leaves 99.0-99.9% of GGUF files |
| GGUF repository bartowski/Llama-3.2-1B-Instruct-GGUF (18 files, 17.16 GB), without the original weights | 29.3% of the repository | same |
| Many fine-tunes of one base on one GPU | light fine-tunes 12.6-26%, Instruct models 37-58% of a full copy | - |
| Speed, one thread, compressing one model file | 351-1122 MB/s (fast profile) | ZipNN 301-380 MB/s |
| Speed, one thread, decompressing | 563-1680 MB/s | ZipNN 1262-1302 MB/s (faster than mlcodec on 3 of 8 files) |

All rows are percentages of the original size (lower is better). Details:
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## 6. What the tests prove

**Front-end tests** ([`tests/`](tests)), run with `python -m pytest tests -q`:

- [`test_safetensors_sha256.py`](tests/test_safetensors_sha256.py), 64 cases: every one of the 65,536 possible
  16-bit values (as bfloat16 and float16, including NaN, infinity, -0 and subnormals), random float32 bit patterns,
  tensors of 1 value up to just over a million, empty tensors, integer, boolean, float64 and FP8 tensors, header
  metadata and padding, a fine-tune against a base with missing, reshaped and differently typed tensors. Each case
  requires the restored file to have the original SHA-256. A wrong base and damaged tensor data must raise an
  error. **62 pass; 2 are known limitations, kept as failing tests on purpose** so they show the day they are
  fixed: FP8 tensors cannot yet be unpacked into a `state_dict`, and a damaged byte in the stored Safetensors
  header is caught only by the SHA-256 file, not by mlcodec itself.
- [`test_stubs.py`](tests/test_stubs.py), 51 checks: the type hints match the real functions.

**In the rest of the test suite** (same folder; script-style files are run by `test_scripts.py`):

| What is tested | How |
|---|---|
| Every tensor, file and checkpoint comes back exactly | round trips of every float type, shape and profile; checkpoints with optimizer state, nested objects, tied tensors |
| Damaged files are refused, never decoded into wrong numbers | flipped bytes, cut files, wrong references; for GGUF a fuzz test of the parser on damaged files |
| The choice between profiles | `auto` is never worse than the better fixed profile |
| Saving with little memory | the reference kept on disk, or kept coded in memory |
| Training integration | Lightning and Hugging Face callbacks; two-process distributed saves (CPU only) |
| Exact replay of an optimizer step | every replay recipe, chains of steps, damaged input, a wrong reference |
| GGUF repository mode | the C formula equals the reference library's for every supported type; tiny fake repositories rebuilt byte for byte |
| Whole-number data and the integer coder | exact for every integer type and shape, never larger than raw |
| Many versions on one GPU | switching back and forth gives the exact weights (the test runs on the CPU fallback) |

Each release was also run with address, undefined-behaviour and thread sanitizers (128 runs of 700 deliberately
damaged inputs, all clean), and produces the same bytes on Linux x86-64, Linux ARM64, macOS and Windows.

## 7. What was found

The research behind mlcodec, in plain words. The mathematics of each point is in [docs/MATH.md](docs/MATH.md).

**What works and is in the package:**

1. **Read floats as ordered integers.** Neighbouring float values become neighbouring whole numbers, so a small
   change in a weight becomes a small number to store. This is the base of everything else.
2. **Code the change against a reference, with the sign and the size of the change kept together.** This one
   choice is the whole size gain over earlier versions and is smaller than the published numbers of ULPack on all six of
   its own test pairs, and smaller than ULPack re-implemented here on five of them.
3. **Optimizer rules read from the data.** AdamW multiplies untouched weights by one number per step; Adam's
   second moment shrinks by a known factor where the gradient was zero. Stored as rules, a one-step checkpoint
   drops from 35.2% to 29.5%. The same kind of rule holds for SGD, RMSprop, Adamax and others (measured on a
   small test model only).
4. **Replay of one step.** Redoing the optimizer's arithmetic exactly, and storing only the correction, costs
   about 1.1 bytes per parameter for each step.
5. **Empty and repeated values.** Zeros, unchanged values and repeated low halves of numbers get their own short
   codes (Adam's first moment 60.3% instead of ZipNN's 64.1%).
6. **GGUF quants from the finest file.** A quant's codes follow from the finer file by the quantiser's own formula:
   0.08 bits per code instead of 4 or more (computed). The remaining cost is the quant's scale bytes; on two real
   repositories (measured) the quants the method understands took 0-8.2% of their size.
7. **Whole numbers in disguise.** Much published float data is really whole numbers times a step (weather fields,
   star catalogues). Recovering the step: 41-56% smaller than the stored weather archive, every value exact.
8. **Many versions on one GPU.** A fine-tune held as a compact difference next to its base: 12.6-58% of a full
   copy, switched in 7.9-9.7 ms instead of 58.7 ms to upload a full copy.

**What was tried and does not work (measured), and what it taught:**

| Tried | Result | What it taught |
|---|---|---|
| A low-rank part plus an exact remainder for fine-tunes | no gain | "Capturing most of the energy" does not save bits: the cost is in the lowest bits |
| Predicting a quant from a coarser quant instead of the finest file | 3x worse | always use the finest file as the reference |
| Compressing activations or the KV cache without loss | about 1.5x, the same for every method | no rule exists there: the low bits are random |
| Neighbouring channels, tokens or layers as context | 0.02-0.44 bits | same reason |
| Two extra block forms (unchanged values, small steps) | faster decoding, no smaller files | kept, but labelled as speed, not size |
| The optimizer rule on dense large-scale pretraining | no gain | a rule is kept per tensor only when it measurably helps |

**The four sentences that sum it up:**

1. One discovery, proved in many places: find the rule that made the numbers, store the rule and the remainder.
2. Where no rule exists, every coder lands in the same place (about 65% for bfloat16 weights), so the savings come
   from a second, related file.
3. A rule is kept per tensor by measurement, never by its name: the same rule is worth 6 points on a fine-tune and
   nothing on dense pretraining.
4. A closed direction is still useful: it leaves a package ability, a format requirement, or a quick test that saves
   the next experiment.

## 8. Limits

The full list is in the [README](README.md#limitations). The main ones: a file stored against a reference needs that
same reference to be restored; GGUF files gain little without the original weights; the stored Safetensors header has
no checksum of its own (the SHA-256 file catches it); the file format is frozen as version 1 (SPEC.md).

## 9. Where to read more

| Document | For |
|---|---|
| [README](README.md) | quick start, main results, limitations |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | the measurements against other tools |
| [docs/gguf](docs/gguf/README.md) | the GGUF module: first steps, how-to guides, commands |
| [docs/MATH.md](docs/MATH.md) | the mathematics of every stage, with proofs that each one is lossless |
| [docs/PRIOR_ART.md](docs/PRIOR_ART.md) | what is known elsewhere, mechanism by mechanism |
| [docs/API.md](docs/API.md) | every function and command |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | how the pieces fit together |
| [docs/GLOSSARY.md](docs/GLOSSARY.md) | every term in one or two sentences |
| [dsc-core](https://github.com/sofffik/dsc-core) | a separate package: the same principle, used while a network trains |

## Licence

Free for personal, research and noncommercial use (PolyForm Noncommercial 1.0.0). **Any commercial use, including
internal use inside a company, needs a written licence from the author, Sofia Budman**: see
[COMMERCIAL.md](COMMERCIAL.md). Companies may evaluate it free for 60 days, without production use (same file).
