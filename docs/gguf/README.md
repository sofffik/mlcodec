# GGUF module

A GGUF quant such as `Q4_K_M` is computed from the original weights of a model. This module stores the computation instead of
the result: a small recipe. When you need the file, mlcodec rebuilds it byte for byte and checks its SHA-256.

New here? Read [Getting started](getting-started.md), then pick a task from [How-to guides](how-to.md).

## Guides

| Page | What you learn |
| --- | --- |
| [Getting started](getting-started.md) | Install, pack, unpack and check a first file. Nothing is downloaded |
| [How-to guides](how-to.md) | Keep many quants, check a download, publish a recipe, build on demand, repeat an experiment |
| [How it works](how-it-works.md) | The idea in plain language |
| [Limits](limits.md) | When not to use it |
| [Questions and problems](faq.md) | What a message means and what to do |

## Reference

| Page | Contents |
| --- | --- |
| [Commands](commands.md) | All nine commands, their options and exit codes |
| [Python](python.md) | The functions behind the commands |
| [Compatibility](compatibility.md) | Systems, Python and NumPy versions, other packages, other languages |
| [Sizes and speed](../GGUF_REPO.md) | Measurements with machines and files, credit and prior art |
| [What `gguf-verify` proves](../GGUF_VERIFY.md) | The 24 files tried, and what an answer does not tell you |
| [Technical description](../GGUF_REPO_TECHNICAL.md) | Container, search, rounding, restore pipeline, GPU |

Small programs you can run: [examples/gguf](../../examples/gguf/README.md).

## Which version you need

| | 0.2.12.post1 | 0.2.13 |
| --- | --- | --- |
| `gguf-pack`, `gguf-unpack`, `gguf-info`, `gguf-rank` | yes | yes |
| `gguf-verify`, `gguf-recipe`, `gguf-pull`, `gguf-mirror`, `gguf-restore` | no | yes |
| `--gpu`, `--format2` | no | yes |
| Faster search for the IQ types, Q2_K and Q3_K, and on ARM | no | yes |

These pages describe 0.2.13. In 0.2.12.post1 `gguf-pack` and `gguf-unpack` could delete files of the same name: please update.

Developed independently by Sofia Budman. Prior art: ggufpacker, arXiv 2610.19498, ZipLLM. See
[credit and prior art](../GGUF_REPO.md#credit-and-prior-art).
