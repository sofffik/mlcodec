# MLCodec Versions

Keep one PyTorch model and several fine-tunes on the same GPU. Each fine-tune stores
the bits needed to turn the base weights into its weights. Switch in place without
loading a checkpoint during a request. The model keeps its parameter objects.

In an [earlier T4 benchmark](https://github.com/sofffik/mlcodec/blob/ac0cc510f6e3cafdb0272d4629d078c6fbff12ac/benchmarks/results/server-0.2.12/colab_T4_versions_on_card.txt)
three SmolLM2-360M fine-tunes from trantam31 took 89, 157 and 198 MB in deltas.
Including the 0.72 GB base, that works out to roughly **1.16 GB for weights**
compared with 2.88 GB for four full copies. Unrelated weights can cost a full copy.
Allow extra memory for decoding, activations and serving caches.

[Read the practical guide and the math](GUIDE.md) for deployment examples, memory estimates,
bit-exact switching and the cost of frequent version changes.

## Install

Install PyTorch for your hardware first. From this directory run the following.

```sh
python -m pip install .
# For .safetensors files and directories of shards
python -m pip install ".[safetensors]"
```

The standalone package uses PyTorch and NumPy. It runs independently of the main
mlcodec package and its C libraries. During installation setuptools tries to build a
small C++ extension for packing and decoding CPU deltas. Without a working compiler it falls
back to NumPy. On CUDA a compatible Triton installation enables the fused kernel.
PyTorch handles switches when the accelerated path is unavailable.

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
API and this package both read and write the original MLCVERS1 format.

## Serving a model

- Move the model to its final device and dtype before creating the store. All
  FP16 and BF16 parameters must share one device. Construction repacks them into
  a flat buffer. Use one store per model and leave its weights under the store's control.
- Pass a state dict, a safetensors path or a shard directory to `add(name, source)`.
  Parameters are cast to their base dtype. Missing parameters retain the base
  value. Check the returned `missing` count for omitted 16-bit parameters.
  Only named parameters switch. Tokenizers, buffers and KV caches stay outside
  the store. Use fully merged weights for adapter-based fine-tunes.
- `add()` and `load()` verify by default. `use(name)` skips checksum scans by
  default. Use `verify=True` for a check of the resulting 16-bit weights.
  `None` selects the base. Restore it before saving.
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

Run from this directory after installing the package. The benchmark compares
direct switches with explicit transitions through the base on the same synthetic
weights. It warms both paths, synchronizes CUDA, verifies the result and reports
median latency and peak allocated GPU memory. It measures switching separately
from adding a version. Generation speed depends on the model and workload.

```sh
python -m pip install ".[test]"
python -m pytest -q -rs tests
python benchmarks/switch.py --device cpu --elements 1048576 --repeats 5
python benchmarks/switch.py --device cuda --elements 67108864 --repeats 25
```

On a machine with Triton and no GPU, run
`TRITON_INTERPRET=1 python -m pytest -q tests/test_switch.py` to check kernel
arithmetic on the CPU. Measure GPU latency on the target card.

## Licence

Copyright (c) 2026 Sofia Budman. [PolyForm Noncommercial 1.0.0](LICENSE.md).
Commercial use requires a [separate written licence](COMMERCIAL.md).
