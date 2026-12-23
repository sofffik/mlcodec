# mlcodec

**Lossless compression for model weights, checkpoints, fine-tunes and GGUF repositories.**

[![PyPI](https://img.shields.io/pypi/v/mlcodec.svg)](https://pypi.org/project/mlcodec/)
[![Licence: PolyForm Noncommercial](https://img.shields.io/badge/licence-PolyForm%20Noncommercial-blue.svg)](LICENSE.md)
![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)

mlcodec stores a model as its difference from one you already have: the previous checkpoint, the base model or the original
float weights. Every file comes back bit for bit, with the same SHA-256.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/size-dark.svg">
  <img src="docs/size-light.svg" width="880" alt="Size after lossless compression. GGUF repositories: mlcodec 14.6 %, Hugging Face Xet 81.3 %. Fine-tune: mlcodec 27.4 %, ZipNN 40.6 %, one model; the median of 20 is 39 %. Checkpoint: mlcodec 55.0 %, ULPack 57.1 %, ZipNN 62.0 %.">
</picture>

The fine-tune bar is one model, Qwen2.5-1.5B-Instruct; the median of 20 public fine-tunes is 39 %. The GGUF bar needs the original weights,
which are not counted.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how-it-works-dark.svg">
  <img src="docs/how-it-works-light.svg" width="880" alt="A model is compared with its reference number by number, and the small differences go to an entropy coder. For GGUF, the quantisation of llama.cpp is repeated and only what differs is stored. The same reference and the small file give the original file back.">
</picture>

The nearly random low bits of each number are stored cheaply. A damaged block or a wrong base raises an error instead of
returning wrong numbers. The mathematics: [docs/MATH.md](docs/MATH.md).

The file format is [specified](SPEC.md), frozen as version 1, and gives the same bytes on Linux, macOS and Windows, on x86-64 and
ARM64.

## When to use it, and when not to

| Use it | Do not use it |
|---|---|
| You keep many checkpoints of one training run | You have one file and nothing related to it: every lossless tool ends near the same size |
| You keep fine-tunes and their base model | You cannot keep the base, the previous checkpoint or the original weights: they are needed to unpack |
| You keep or publish many GGUF quants and have the original weights | You want a smaller or faster model in memory: use quantisation |
| You want to check that a GGUF file comes from the published weights | The file must open at once: rebuilding a GGUF file takes seconds to minutes |

## Install

```bash
pip install mlcodec
```

There are ready packages for Linux (x86-64 and ARM64, glibc 2.17 or newer), macOS (Intel and Apple silicon) and Windows (x86-64). On other
systems, such as Alpine Linux, pip compiles the C libraries and needs Clang or GCC.

## Quick start

Store a fine-tune against its base, and get the identical file back:

```bash
mlcodec compress fine.safetensors -b base.safetensors -o fine.fdlt
mlcodec decompress fine.fdlt -b base.safetensors -o restored.safetensors
```

Store many GGUF quantisations of one model in one container, against the original float weights:

```bash
pip install "mlcodec[gguf]"
mlcodec gguf-pack repo.fdlg *.gguf --external original.safetensors       # add --imatrix imatrix.dat if you have it
mlcodec gguf-unpack repo.fdlg out/ --external original.safetensors
```

Check that a downloaded GGUF file was really made from the published weights:

```bash
mlcodec gguf-verify model-Q4_K_M.gguf --weights original.safetensors --imatrix imatrix.dat
```

| With GGUF files you can | Guide |
|---|---|
| Keep many quants of one model in little space | [a](docs/gguf/how-to.md#a-keep-many-quants-of-one-model) |
| Check a downloaded file | [b](docs/gguf/how-to.md#b-check-a-downloaded-file) |
| Publish a small recipe folder instead of large files | [c](docs/gguf/how-to.md#c-publish-a-recipe-folder-on-hugging-face) |
| Build a quant on a server when somebody asks for it | [d](docs/gguf/how-to.md#d-build-a-quant-on-demand-on-a-server) |
| Repeat an old experiment on exactly the same file | [e](docs/gguf/how-to.md#e-repeat-an-old-experiment-exactly) |

See what a fine-tune saves on your own files, without writing anything:

```bash
mlcodec check fine.safetensors -b base.safetensors
```

<details>
<summary><b>PyTorch checkpoints with optimizer state</b></summary>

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

Callbacks for PyTorch Lightning and Hugging Face Trainer are in `mlcodec.hooks`.

</details>

<details>
<summary><b>NumPy arrays and PyTorch tensors</b></summary>

```python
import numpy as np, mlcodec

old = np.random.default_rng(0).standard_normal(1_000_000).astype(np.float32)
new = (old * np.float32(0.999)).astype(np.float32)

blob = mlcodec.compress(new, ref=old)                       # NumPy arrays or PyTorch tensors
back = mlcodec.decompress(blob, new.dtype, new.shape, ref=old)
assert back.tobytes() == new.tobytes()
```

</details>

## What to expect

| Your data | Size with mlcodec | Best alternative measured |
|---|---|---|
| 11 GGUF repositories together, original float weights available | **14.6 %**: eight at 0.02-3.8 %, three at 34, 56 and 79 % | Hugging Face Xet: 81.3 % |
| The same, importance matrix also available | **0.03-0.15 %** | not compared: ggufpacker keeps the float file inside |
| GGUF repository, float file kept inside, two repositories | **8.3-9.7 %** | ggufpacker: 9.5-11.3 % |
| Fine-tune against its base, bfloat16 | median **39 %** of 20 public models, from 0 to 67 % | ZipNN: 10-13 points larger on the four models compared with `--compact` |
| Checkpoint against the previous one | **32-78 %** | ULPack: slightly larger on 6 of 6 rows as published, on 5 of 6 re-implemented here |
| One model on its own, bfloat16 | 65.1-66.4 % | ZipNN: 65.5-66.6 %, a tie |

Checkpoint and single-model sizes use `--compact`; without it files are a little larger and load faster.
All tables, machines and competitors: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Limitations

- Lossless only. For a smaller model at a quality cost, use quantisation.
- A file coded against a previous checkpoint or a base needs that same reference to decode.
- One file on its own is a tie with ZipNN, and ZipNN often decodes faster.
- On dense large-scale pre-training the optimizer state gains little beyond a plain difference.
- GGUF: without the original weights there is little to gain, and the same weights are needed again to unpack.
- `gguf-verify` does not check the chat template or the tokenizer ([limits](docs/gguf/limits.md)).
- GGUF: one uploader's codebook files leave 1-2 % of blocks to a patch list (near-ties in the quantiser's search; cause
  not pinned down). The IQ1-IQ3 types are the slow part: 1.7-5.2 MB of file a second on one thread of an EPYC 9V74.
- The Safetensors header (names, shapes, metadata) has no checksum of its own; `examples/safetensors_exact.py` stores
  the file's SHA-256 next to it.
- Framework hooks for FSDP, DeepSpeed and torch DCP are tested on CPU only.
- Not a serving engine: GPU-side decoders that keep weights compressed while a model runs (DFloat11 and others) solve a
  different problem.

## Documentation

| Read | For |
|---|---|
| [Guide](GUIDE.md) | Use cases in plain words |
| [GGUF module](docs/gguf/README.md) | First steps, how-to guides, commands, limits, questions |
| [API](docs/API.md) | Every function and option |
| [Benchmarks](docs/BENCHMARKS.md) | Measured results against other tools |
| [Architecture](docs/ARCHITECTURE.md), [mathematics](docs/MATH.md) | How each stage works |
| [Prior art](docs/PRIOR_ART.md) | What was published before |
| [Contributing](CONTRIBUTING.md), [security](SECURITY.md) | Reporting problems, files from strangers |
| [AGENTS.md](AGENTS.md), [llms.txt](llms.txt) | Coding agents |

`main` holds the latest release, [`dev`](https://github.com/sofffik/mlcodec/tree/dev) the work in progress.

## Related projects

- [mlcodec-gguf](https://github.com/sofffik/mlcodec-gguf): the GGUF part as a package of its own, with the same containers
- [mlcodec-replay](https://github.com/sofffik/mlcodec-replay): go back to any step of a PyTorch training run, bit for bit
- [dsc-core](https://github.com/sofffik/dsc-core): GRPO and full fine-tuning of language models on small GPUs
- [ffmpeg-dcx](https://github.com/sofffik/ffmpeg-dcx): lossless video, audio and float depth codecs for FFmpeg

## Licence

Free for personal use, study, research and noncommercial organisations under
[PolyForm Noncommercial 1.0.0](LICENSE.md). Companies can evaluate it free for 60 days, without production use. Other
commercial use needs a paid licence: see [COMMERCIAL.md](COMMERCIAL.md).

Copyright © 2026 Sofia Budman. To cite mlcodec, use [CITATION.cff](CITATION.cff). Tables and quantisation routines in `src_c/ggufq*` come from or follow ggml (MIT).
Built with AI coding agents under my direction. Design, research questions and validation are mine.
