# Turn a LoRA adapter into a switchable model version

Use `add_lora` with a local adapter and the original dense base. It merges
the low-rank matrices once during registration. A request then uses the
same inference model and switching code as other packed versions. A dense
delta can consume much more memory than the original low-rank factors.
Inspect the reported size before choosing this representation.

## Run a CPU example

```python
import torch
from mlcodec_lora import add_lora
from mlcodec_versions import VersionStore

layer = torch.nn.Linear(4, 3, bias=False, dtype=torch.float16).eval()
base = layer.weight.detach().clone()
store = VersionStore(layer)
adapter = {
    "lora_A.weight": torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.]]),
    "lora_B.weight": torch.tensor([[1., 0.], [0., 1.], [1., 1.]]),
}
info = add_lora(store, "sales", adapter, alpha=3, rank=2, chunk_rows=2)
print(info)
store.use("sales", verify=True)
expected = (base.float() + 1.5 * (adapter["lora_B.weight"] @ adapter["lora_A.weight"])).half()
assert torch.equal(layer.weight, expected)
store.use(None, verify=True)
assert torch.equal(layer.weight, base)
```

## Import a local adapter

Install the optional safetensors dependency with `python -m pip install ".[safetensors]"`.
For a compatible PEFT directory use `add_lora(store, "sales", "adapters/sales")`.
The directory must have `adapter_model.safetensors`. A neighboring
`adapter_config.json` can supply `lora_alpha` and `r`. For a standalone file
use `add_lora(store, "sales", "sales.safetensors", alpha=16)`. The reader
accepts local tensor dictionaries and safetensors only. It never imports
adapter code or unpickles model files.

For a layer named `encoder.0`, use `encoder.0.lora_A.weight` and
`encoder.0.lora_B.weight`. A single leading `base_model.model.` wrapper
and a consistent adapter tag such as `.default` before `.weight` are
supported. Every target must resolve unambiguously. Supply the complete
adapter and match the exact base checkpoint and tokenizer yourself. Names
and dimensions alone cannot validate checkpoint identity.

## Merge and memory costs

For a layer with weight matrix $W$ of shape $m \times n$, factor $A$ has
shape $r \times n$ and $B$ has shape $m \times r$. Registration computes

$$
W' = \operatorname{cast}_{\mathrm{base}}\left(W + (\alpha/r) B A\right).
$$

- Supply a positive `alpha` unless the configuration provides it. The
  common rank is inferred from the matrices when omitted. Explicit settings
  must agree with the file configuration.
- CPU matrix multiplication uses FP32 inputs with CPU autocasting disabled.
  Each update is cast to the base FP16 or BF16 type. The store preserves
  the resulting bits. Other kernels, chunk sizes, matmul precision settings,
  or applying the adapter during the forward pass may round differently.
- The merge keeps the factors and one full merged target layer in host
  memory. The FP32 update uses at most `chunk_rows` output rows at a time
  (default 256). The ordinary packer also needs its own scratch space.
  Pass `streaming=True` to avoid the model-sized unpacked delta. This option
  recomputes each merge during the packer's second pass.
- Run registration on an idle store. Each merge starts from the base and
  restores the previous selection. Cache residency can change. Omitted
  parameters retain their base values and count toward the usual
  `missing` statistic. Save the result with the normal archive writer.

## Supported subset

Use ordinary, untied `torch.nn.Linear` weights in FP16 or BF16, with dense
FP16, BF16 or FP32 factors, a single rank and one positive scale. The
importer rejects incomplete pairs, duplicate targets, incompatible shapes,
unsupported matrix types, nonfinite merged values and extra adapter keys.
DoRA, rank-stabilized scaling, per-layer ranks, modified-base initialization,
transposed weights, trained biases, saved extra modules, quantized layers
and multiple adapters per import are outside this subset. For raw factors
without a configuration, the caller must establish standard LoRA semantics.
