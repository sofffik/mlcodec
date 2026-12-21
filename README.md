# MLCodec Versions

Keep several fine-tunes of one PyTorch model on a GPU or CPU. Each fine-tune stores
the bits needed to turn the base weights into its weights. Switch in place without
loading a checkpoint during a request. The model keeps its parameter objects.

In an [earlier T4 benchmark](https://github.com/sofffik/mlcodec/blob/ac0cc510f6e3cafdb0272d4629d078c6fbff12ac/benchmarks/results/server-0.2.12/colab_T4_versions_on_card.txt)
three SmolLM2-360M fine-tunes from trantam31 took 89, 157 and 198 MB in deltas.
Including the 0.72 GB base, that works out to roughly **1.16 GB for weights**
compared with 2.88 GB for four full copies. Unrelated weights can cost a full copy.
Allow extra memory for decoding, activations and serving caches.

[Read the practical guide and the math](GUIDE.md) for deployment examples, memory estimates,
bit-exact switching and the cost of frequent version changes.

[Open the Colab demo](https://colab.research.google.com/github/sofffik/mlcodec/blob/mlcodec-versions/examples/Colab.ipynb) · [Run locally](examples/Colab.ipynb) · [See CPU results](docs/results.md)

## What's new in 0.5.0

For a CPU worker that alternates between two fine-tunes, [CompactPair](docs/compact.md)
keeps the faster direct route and just one base delta. The working model
and streams for two FP16 SmolLM2-360M pilots take **1,337 MB**, down from
1,670 MB with both base deltas and the shortcut. Returning from the more
distant endpoint to the base takes two steps.

The C++ extension now decodes all four packed widths with AVX2 or AVX-512.
[Measure CPU switching and prompt time separately](docs/cpu.md), then
[compare the results on two full checkpoints](docs/results.md).
New archives check parameter shapes, ties and higher-precision base values.
[Explicit verification](docs/verification.md) checks even a repeated selection.

## Try 100 versions on CPU

After installation run `python examples/many_versions.py`. The example creates
100 small versions, loads three from a local archive, and checks that six
independent requests return the same answers when grouped into three batches.
It requires no model download, GPU or account.

## Choose a workflow

| Goal | Entry point | What to expect |
|---|---|---|
| Build versions with less temporary RAM | [Chunked packing](docs/packing.md) | Trade an extra preparation pass for lower peak allocations. |
| Serve two fine-tunes on CPU | [Compact pair](docs/compact.md) | Keep direct A ↔ B switching and the smaller base delta. |
| Tune first-token time on CPU | [CPU benchmark](docs/cpu.md) | Compare PyTorch inference threads and native switching threads separately. |
| Accelerate direct CPU switches | [C++ SIMD and threads](docs/native.md) | Use AVX2 or AVX-512 when available and tune the per-store thread limit. |
| Register an adapter | [LoRA import](docs/lora.md) | Merge supported linear layers into switchable versions on CPU. |
| Serve requests as they arrive | [Online batching](docs/online.md) and [local HTTP](docs/http.md) | Limit queue size, group by version and return one result per caller. |
| Compare related checkpoints | [Version graph](docs/graph.md) | Find the smallest direct center and build an experimental in-memory CPU tree. |
| Store rarely used versions in RAM | [Adaptive blocks](docs/blocks.md) | Reuse identical blocks and restore selected versions on demand. |
| Work with a large archive | [Streaming saves and mapped reads](docs/archives.md) | Save safely, keep direct pairs and load only named versions. |
| Skip unchanged weights | [Sparse switching](docs/cache.md#skip-unchanged-blocks) | Select changed CPU runs automatically for suitable direct pairs. Test the optional Triton path separately. |
| Select direct pairs from a trace | [Switch planner](docs/planner.md) | Bound the number and packed size of shortcuts. |
| Keep popular versions ready | [Serving policy](docs/serving.md) | Spend an explicit extra memory budget on full copies and plan pairs for the remaining traffic. |
| Serve independent requests | [Version batching](docs/batching.md) | Use `route_policy="pairs"` to reduce passes via the base within a bounded window. Return outputs in input order. |
| Reduce peak VRAM at startup | [CPU preparation](docs/cache.md#start-a-pair-with-one-gpu-weight-buffer) | Prepare the pair on CPU and use `store = host.copy_to("cuda")` to allocate one destination weight buffer. |
| Limit GPU storage | [Bounded cache](docs/cache.md) | `VersionStore(model, cache_bytes=...)` keeps recent deltas on device. |
| Repeatedly switch the same pair | [Direct deltas](docs/cache.md) | `store.add_pair("a", "b")` keeps a single reversible stream on device during repeated A ↔ B switches. |
| Reduce time to first token | [Prompt prefill](docs/benchmark.md#first-token-inference) | Project only the final position on compatible models. Test CUDA graph replay separately. |
| Read a large archive | [Mapped reader and optional Rust validator](docs/rust.md) | `VersionStore.load(model, path, loader="auto")` validates packed offsets. |
| Start computing before later stages finish switching | [Layer streaming](docs/streaming.md) | Experimental CUDA overlap for independent stages of an eval-mode `nn.Sequential`. |
| Serve offline requests through vLLM | [Worker adapter](docs/vllm.md) | Experimental single-worker eager Llama or Qwen2 with native snapshots. |
| Compare latency and memory | [Five-route benchmark](docs/benchmark.md) | Validate parameter bits and first-token logits, then compare measured latency and CUDA memory. |

## Install

With PyTorch installed, get the standalone package directly from the public archive.
You can skip this step in [Colab](https://colab.research.google.com/github/sofffik/mlcodec/blob/mlcodec-versions/examples/Colab.ipynb). Select **Run all** to run the checks and download the results.

```sh
python -m pip install "https://github.com/sofffik/mlcodec/archive/refs/heads/mlcodec-versions.zip"
```

For a local copy with the examples, tests and benchmarks, clone just this branch.

```sh
git clone --depth 1 --single-branch --branch mlcodec-versions https://github.com/sofffik/mlcodec.git mlcodec-versions
cd mlcodec-versions
python -m pip install .
# For .safetensors files and directories of shards
python -m pip install ".[safetensors]"
```

This distribution branch puts the library at the repository root. It shares Git
history with MLCodec. Keep changes to the full project in its
[versions_lib directory](https://github.com/sofffik/mlcodec/tree/extract-mlcodec-versions/mlcodec/versions_lib).
Do not merge this branch into the full project.

The standalone package uses PyTorch and NumPy. It runs independently of the main
mlcodec package and its C libraries. During installation setuptools tries to build a
small C++ extension for packing and decoding CPU deltas. For a single-level
pair it applies or undoes the difference directly in the live weights.
Without a compiler the CPU path uses NumPy and the stored block offsets.
CUDA uses the fused Triton kernel when available and PyTorch otherwise.

## Try it without a download

```python
import torch
from mlcodec_versions import VersionStore

device = "cuda" if torch.cuda.is_available() else "cpu"
model = torch.nn.Linear(64, 32, bias=False, dtype=torch.float16, device=device).eval()
base = model.weight.detach().cpu().clone()
a, b = base.clone(), base.clone()
a[0, 0] = 1
b[0, 0] = 2

store = VersionStore(model)
print(store.add("a", {"weight": a}))
print(store.add("b", {"weight": b}))
store.use("a")
store.use("b")                 # direct A -> B
assert model.weight[0, 0].item() == 2
store.use(None, verify=True)   # restore the base
assert torch.equal(model.weight.cpu(), base)
store.save("versions.mlcv")
```

To reload, pass a fresh model with **the original base weights** to
`VersionStore.load(fresh_base, "versions.mlcv")`. The file contains deltas and
metadata. Keep the base checkpoint separately. The bundled `mlcodec.versions`
API and this package read earlier MLCVERS1 files. New files include a
[base manifest](docs/archives.md#verify-the-base-model). Load with
`strict_base=True` to require it. For the original header, use
`store.save(path, legacy=True)`. Storing direct pairs requires a reader
that supports the 0.3.0 extension.

## Serving a model

- Choose the final dtype and either create the store on the target device or [stage it on CPU](docs/cache.md#start-a-pair-with-one-gpu-weight-buffer). All
  FP16 and BF16 parameters must share one device. Construction repacks them into
  a flat buffer. Use one store per model and leave its weights under the store's control.
- Pass a state dict, a safetensors path or a shard directory to `add(name, source)`.
  Parameters are cast to their base dtype. Missing parameters retain the base
  value. Check the returned `missing` count for omitted 16-bit parameters.
  Only named parameters switch. Tokenizers, buffers and KV caches stay outside
  the store. Use merged weights or [import a supported LoRA adapter](docs/lora.md).
- `add()` and `load()` verify by default. `use(name)` skips checksum scans by
  default. Use `verify=True` to check the 16-bit checksum and the exact
  bytes of other parameters, even for the active version. If a failed
  switch leaves the state invalid, rebuild from a clean base before
  serving more requests. `None` selects the base. Restore it before saving.
- Serialize switching and inference on the model. Finish a request before
  switching, use the same CUDA stream or synchronize streams, and keep
  per-version caches separate. Group requests for the current version where possible.
- `info(name)["bytes"]` and `memory_bytes()` count packed 16-bit deltas.
  Changed FP32 parameters use separate full copies. The base, temporary
  buffers and host copies also require memory.

## Why one pass works

The packer treats FP16 and BF16 bit patterns as reversible ordered integers.
In that representation A and B are the base plus their respective deltas.
The switch computes `(current - delta_A + delta_B) mod 65536` before converting
back to bits. This avoids floating-point rounding, even across the sign boundary.

Triton decodes the narrower streams of exceptional values first, when present.
The final kernel reads and writes the main weight buffer once. Direct switching
can hold two decoded escape streams at once. When peak memory matters, compare
it with explicitly calling `use(None)` before `use("b")`.

## Tests and benchmark

Run from this directory. The short switch benchmark uses synthetic FP16
weights. The comparison benchmark accepts real language model checkpoints and
separates switching from first-token latency. Both warm up before timing.
The streaming experiment uses a different, sequential network.

```sh
python -m pip install ".[test,benchmark]"
python -m pytest -q -rs tests
python benchmarks/switch.py --device cpu --elements 1048576 --repeats 5
python benchmarks/compare.py --device cpu --tiny-hf --repeats 3
python benchmarks/cpu.py --threads 1 4 --switch-threads 4 --compact
python benchmarks/batching.py
# On CUDA hardware
python benchmarks/streaming.py --device cuda --repeats 25
```

On a machine with Triton and no GPU, run
`TRITON_INTERPRET=1 python -m pytest -q tests/test_switch.py` to check kernel
arithmetic on the CPU. Measure GPU latency on the target card.

## Licence

Copyright (c) 2026 Sofia Budman. [PolyForm Noncommercial 1.0.0](LICENSE.md).
Commercial use requires a [separate written licence](COMMERCIAL.md).
