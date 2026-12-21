# Pack large checkpoints in chunks

By default the packer reads each input once and builds a full temporary
array of 16-bit differences. Use `streaming=True` when preparation runs
short of host RAM. It counts exceptions on the first pass, allocates
the final streams and fills them in chunks on the second pass. Keep the
source unchanged until both passes finish.

```python
import torch
from mlcodec_versions import VersionStore

model = torch.nn.Linear(1024, 2048, bias=False, dtype=torch.float16).eval()
store = VersionStore(model)
for name, shift in [("a", 1), ("b", 2)]:
    w = model.weight.detach().clone()
    w.view(torch.int16)[0] += shift
    store.add(name, {"weight": w}, streaming=True)

store.add_pair("a", "b", streaming=True)
store.prepare_pair("a", "b")
store.use("b", verify=True)
assert torch.equal(model.weight, w)
store.use(None, verify=True)
```

For a real checkpoint, replace the dictionary with its safetensors path
or shard directory. A direct pair reads its two packed endpoints twice.
These are preparation passes. Once built, a pair uses the same reversible
switch in either mode. Verification can add separate checks.

With $N$ weights, a full difference array costs $2N$ bytes. The streaming
packer processes up to $2^{20}$ differences at once and carries partial
blocks between chunks. The output, offsets, optional mask, live model,
input tensors, dtype conversions, copies of changed higher-precision
parameters and verification still need space. A loader or a LoRA merge
may materialize an entire input layer.

See the [measured allocation and timing tradeoff](results.md) for one
large FP16 pair. To control GPU startup memory, build on the CPU first
and [copy the prepared store to the device](cache.md#start-a-pair-with-one-gpu-weight-buffer).
[Layer streaming](streaming.md) addresses a separate problem during inference.
