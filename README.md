# mlcodec

**Lossless compression for machine-learning models: checkpoints, fine-tunes, quantised repositories.**
A model hub keeps ten quantisations of the same weights; a training run saves almost the same checkpoint hundreds of
times. mlcodec notices, stores the difference, and gives back every bit — a restored `.safetensors` file has the same
SHA-256 as the original.

By **Sofia Budman** ([sofffik](https://github.com/sofffik)). Free for personal, research and noncommercial use;
commercial use needs a licence from the author ([details](#licence)). The file format is frozen as version 1.

## Why

- **Training writes the same model again and again.** Each checkpoint is the model plus its optimizer state — about
  3x the model for Adam — and a run saves hundreds of them.
- **Fine-tunes are mostly their base.** Most of their numbers moved only slightly, yet each one is stored in full.
- **A GGUF repository is one set of weights in ten disguises.** Q4_K_M, Q6_K and Q8_0 are all computed from the same
  float tensors.
- **zip, zstd and xz see bytes, not numbers.** They cannot tell that two floats are neighbours.

## How it works

mlcodec reads tensors as numbers and codes each one against the closest thing it already has: the previous
checkpoint, the base model, the original float weights. The exponent and top bits of a float carry structure and go
to an entropy coder; the low mantissa bits are close to random and travel cheaply. For GGUF files it goes further: it
re-runs llama.cpp's quantiser — reproducing even which multiply-adds the uploader's compiler fused — and stores only
the bytes that come out different. And when floats turn out to be whole numbers times a hidden step, it finds the
step and stores the whole numbers.

## Where it stands

Measured on GitHub-hosted servers unless noted; every round trip checked bit for bit. Sizes are a share of the
original: lower is better.

| case | mlcodec | best other, same data |
|---|---|---|
| a checkpoint against the previous one: the six rows of ULPack's own benchmark | smaller than the published ULPack on 6 of 6 | ULPack re-implemented here and run on the same machine: smaller than mlcodec on 1 of 6 rows; mlcodec decodes 2.6-3.1x faster |
| a fine-tune against its base, bfloat16 | 44.9-45.8 % (true fine-tunes 6-47 %, median about 24 %) | ZipNN 54.4-54.9 % |
| one model on its own, bfloat16 | 65.1-66.4 % | ZipNN 65.5-66.6 % (a tie); Hugging Face Xet 84.5-86.8 % |
| 11 public GGUF repositories, 109 GB | **14.6 %** | Xet 81.3 % |
| GGUF repositories when the original weights and the importance matrix are available | **0.03-0.15 %** | ggufpacker, which keeps the float file inside: 9.5-11.3 % |
| an exact optimizer step on sampled A100 and T4 states | 1.08–1.16 bytes per parameter | 6.27–7.21 for a plain difference |

## Quick start

```bash
pip install mlcodec        # not on PyPI yet
```

### Command line

```bash
# a fine-tune stored against its base model
mlcodec compress fine.safetensors -b base.safetensors -o fine.fdlt
mlcodec decompress fine.fdlt -b base.safetensors -o fine.safetensors     # the identical file back

# a model on its own
mlcodec compress model.safetensors -o model.fdlt

# try it first: compress, decompress, compare, print size and speed; writes nothing
mlcodec check fine.safetensors -b base.safetensors

# profiles: default = fast to load; --compact = smallest; --storage 100 = whatever loads fastest at 100 MB/s
mlcodec compress fine.safetensors -b base.safetensors --storage 100
```

### Training checkpoints (PyTorch)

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

### Tensors

```python
import numpy as np, mlcodec

old = np.random.default_rng(0).standard_normal(1_000_000).astype(np.float32)
new = (old * np.float32(0.999)).astype(np.float32)

blob = mlcodec.compress(new, ref=old)                       # NumPy arrays or PyTorch tensors
back = mlcodec.decompress(blob, new.dtype, new.shape, ref=old)
assert back.tobytes() == new.tobytes()
```

### Check it on your own files

```bash
python bench.py model.safetensors                            # mlcodec fast and compact, zstd -19, ZipNN if installed
python bench.py fine.safetensors --base base.safetensors     # a fine-tune against its base
```

`bench.py` checks every round trip bit for bit and the restored file by SHA-256.

---

## Measured results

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
| SDSS survey images, 11 frames | 4.64 bits a pixel | the archive 8.92; pcodec 10.45 |

Where floats hide no whole numbers it is level with pcodec and OpenZL, and pcodec decodes 3-4x faster. The same effect
in pcodec was reported to its maintainer ([pcodec#435](https://github.com/pcodec/pcodec/issues/435)); a fix is in
preparation. Write-up: [docs/HIDDEN_WHOLE_NUMBERS.md](docs/HIDDEN_WHOLE_NUMBERS.md).

### 7. MLCodec Replay 1.2 · Training history for PyTorch

[MLCodec Replay](replay/README.md) is also a standalone package. From this checkout, run
`python -m pip install ./replay` and `import mlcodec_replay as replay`. The full installation
supports `from mlcodec import replay` with the same step format and API.

Use `Replay.create()` to start a history and `record()` in place of `optimizer.step()`.
Restore a numbered step, compare states with `diff()` or preview a different learning rate
for one stored gradient with `what_if(step=12, lr=0.006)`. Use `branch()` to continue
training independently. A `rollback()` preserves the old tip on a backup branch.
Try `python -m mlcodec_replay.demo` after installing standalone Replay and PyTorch.
For a longer comparison, `run.explore()` trains and scores a branch for each learning
rate. Run `python -m mlcodec_replay.explore_demo` to try four rates on CPU.

Use `TrainingState` to capture model buffers, random generators, a scheduler and a stateful
sampler alongside the FP32 optimizer tensors. `Replay.resume()` verifies the branch at startup
and creates a recovery branch if its tip is unusable. `run.optimize()` compares a bounded
grid of optimizer settings from the same step. See the [standalone guide](replay/README.md)
for supported configurations and recovery limits.

Try the local dashboard with a synthetic CPU experiment and PyTorch installed.

```bash
mlcodec-replay demo demo-history --advanced --output studio.html
mlcodec-replay ui demo-history --open
```

Replay 1.2 uses faster lossless compression for large FP32 corrections.
[Background commits](replay/STORAGE.md#background-groups) can share a transaction
across several updates. Each step remains independently selectable after commit.

The demo triggers a safe retry on an isolated branch and ranks Bayesian trials.
The [training guard](replay/GUARD.md) detects anomalies while training. Explore
[adaptive storage](replay/STORAGE.md), [bounded history](replay/RETENTION.md),
[framework adapters](replay/INTEGRATIONS.md) and [CPU DDP](replay/DISTRIBUTED.md).

On [ten sampled GPU captures](research/finish/results/replay_shipped_results.txt), the optimizer delta took
1.08–1.16 bytes per parameter. This excludes full snapshots, the index and optional training state. Run the [training benchmark](benchmarks/replay_training.py) to
measure every parameter and verify the next update after restoration on your own hardware.

### 8. Many fine-tunes of one base on one GPU (experimental, `mlcodec.versions`)

The base stays on the card; each other version is a compact difference a Triton kernel turns back into the exact
weights. Switching a SmolLM2-360M version takes 7.9-9.7 ms against 58.7 ms to upload a full copy (L4); a light
fine-tune costs 12.6 % of a full copy, an instruction-tuned one 58.4 %. Serving throughput rises only 1.07-1.25x: the
gain is memory, not speed.

### 9. Reliability

- The same bytes on Linux x86-64, Linux ARM64, macOS ARM64 and Windows, for any thread count.
- Every block carries a checksum of its decoded values: damaged data, or loading against the wrong base, raises an
  error instead of returning numbers.
- Address, undefined-behaviour and thread sanitizers on damaged inputs every release; a frozen-format test checks that
  today's code reads version-1 files byte for byte.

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
  services: see [COMMERCIAL.md](COMMERCIAL.md), or reach the author through GitHub ([sofffik](https://github.com/sofffik)).
- One table in the C sources comes from ggml (MIT); its notice is in [LICENSE.md](LICENSE.md).

If you use mlcodec in published work, please cite it ([CITATION.cff](CITATION.cff)).
Code written with AI coding assistants under the author's direction.
