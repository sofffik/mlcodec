# Check a live version and recover from a failure

A switch changes the weights in place. For a worker that receives several
requests for the same version, a repeated selection can skip the update.
Starting with 0.5.0, an explicit verification still runs on that selection.

```python
import torch
from mlcodec_versions import VersionStore

model = torch.nn.Linear(8, 4, dtype=torch.float16).eval()
store = VersionStore(model)
target = {"weight": torch.ones_like(model.weight)}
store.add("shop", target)
store.use("shop", verify=True)
store.use("shop", verify=True)  # Check again without switching.
```

## What is checked

- The store checks the two checksums of its flat FP16 and BF16 values and
  confirms the named parameters still point to their slices of that buffer.
  It compares the bytes of other parameters with their stored values.
  The extra comparison distinguishes positive and negative zero and
  preserves the representation of NaNs.
- Use `verify=True` when testing a new deployment, validating a stored
  checkpoint or diagnosing suspected changes to a model. The usual
  `use(name)` avoids these scans. A checksum is a diagnostic. For
  acceptance testing, [compare every parameter bit and the first-token
  logits with an independent reference](cpu.md).
- [Archive checks](archives.md#verify-the-base-model) run when loading a
  file. The archive's base manifest also checks parameter sharing and the
  original values of extra parameters. Keep the original tokenizer,
  architecture configuration and buffers with the base checkpoint.
- Finish generation before switching. Keep the store as the sole writer
  of its parameters and handle each generation's KV cache separately.

## After an exception

A failed post-switch verification triggers a rollback attempt. The store
can serve further requests only after it confirms recovery of the base.
A mismatch on an unchanged selection, an interrupted update or a failed
rollback can leave the working weights unreliable. A blocked store raises
`VersionError` on further selections, saving and copying. Stop using the
model, create a fresh base instance and load a known-good archive. Raw
calls to the underlying model bypass the store's checks.

## Why the CPU scan uses less temporary memory

For a raw unsigned 16-bit pattern $x_i$, the two stored sums are

$$
S_1=\sum_i x_i,\qquad S_2=\sum_i x_i (1+i\bmod 251).
$$

The factor repeats every 251 positions. Arrange the flat values as rows
with 251 columns and accumulate the columns in unsigned 64-bit integers.
Add a partial final row into the first few columns. For each column $j$,
let $C_j=\sum_{k:251k+j<N} x_{251k+j}$. Then

$$
S_1=\sum_{j=0}^{250} C_j,\qquad
S_2=\sum_{j=0}^{250} (1+j) C_j.
$$

For a tensor starting at a nonzero global offset, rotate the factors by
that offset. The CPU implementation reuses the existing weight buffer
and keeps 251 accumulators. CUDA retains its chunked verification path.
