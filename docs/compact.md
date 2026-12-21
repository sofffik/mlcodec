# Keep a direct pair and one base delta

A worker that alternates between shops A and B needs a fast direct switch.
It may also need to return to the original model between evaluations.
`CompactPair` keeps the direct A ↔ B stream and the smaller of the two
base deltas. The shop with that smaller delta is the **anchor**.

With A as the anchor, going from B back to the original takes two steps,
B → A → base. Requests between A and B still need only one step in
either direction. All three models share one working set of CPU weights.

## Try it on CPU

```python
import torch
from mlcodec_versions import VersionStore
from mlcodec_compact import CompactPair

model = torch.nn.Linear(256, 256, bias=False, dtype=torch.float16).eval()
with torch.no_grad():
    model.weight.fill_(1)
store = VersionStore(model, cpu_threads=4)
a = model.weight.detach().clone()
b = a.clone()
a.view(torch.int16).flatten()[::101] += 1
b.view(torch.int16).add_(6)
store.add("A", {"weight": a})
store.add("B", {"weight": b})

pair = CompactPair.from_store(store, "A", "B")
report = pair.summary()
assert pair.anchor == "A"
assert pair.path("B", None) == ("B", "A", None)
assert report["original_bytes"] - pair.memory_bytes() == store.info("B")["bytes"]
print(report)
del store, model

pair.use("A", verify=True)
assert torch.equal(pair.model.weight, a)
pair.use("B", verify=True)
assert torch.equal(pair.model.weight, b)
pair.use(None, verify=True)
assert torch.all(pair.model.weight == 1)
```

Call `CompactPair.from_store(store, a, b)` with two different registered
versions. On a tie, the first argument becomes the anchor. Construction
leaves the source model, its active version and its cache unchanged.
The new model starts on the original base. Tied parameters stay tied.
The model must support the same independent copy operation as
[`VersionStore.copy_to`](cache.md).

The constructor reuses a single-level direct stream when available,
including its CPU ranges for [sparse updates](cache.md#skip-unchanged-blocks).
Otherwise it builds the stream in chunks from the two host deltas and
selects CPU ranges automatically. The source pair registry stays unchanged.
A single-level stream can cost more
bytes than a multi-level stream. The CPU thread limit is inherited from
the source. The source cache limit applies only to that source.

## What the byte counts cover

For a working model with 16-bit weight storage $W$, base deltas of sizes
$D_A$ and $D_B$, and a direct stream of size $P$, the retained weight and
stream bytes are $W + \min(D_A, D_B) + P$. The ordinary store with the
same shortcut retains $W + D_A + D_B + P$. For a given direct stream,
dropping the larger base delta saves $\max(D_A, D_B)$.

| Field in `pair.summary()` | Meaning |
|---|---|
| `anchor`, `anchor_bytes` | Selected endpoint and its retained base delta. |
| `pair_bytes` | Single-level direct stream including block offsets and literals. |
| `original_bytes` | Both selected base deltas plus this single-level direct stream. A reference size even if the source had no shortcut. |
| `packed_bytes` | Retained anchor and pair streams, also returned by `pair.memory_bytes()`. |
| `weight_bytes`, `buffer_bytes` | Working model parameters across all dtypes and its registered buffers. |
| `extra_bytes` | Copies of the base's other parameters and the changed values for each endpoint, including FP32 tensors. |
| `run_bytes` | CPU ranges for skipping unchanged blocks. |
| `total_bytes` | Sum of packed streams, working weights, buffers, extra snapshots and CPU ranges. |

These are logical payload sizes. Peak process memory also depends on
scratch space, allocator overhead, the source store and any retained
reference checkpoints. Both models coexist during construction. Release
the source and any other owners of the redundant stream to free its
allocation. With a [mapped source](archives.md), the retained views can
keep the entire file mapped. Keep that file immutable throughout use.

## Serving and recovery

- Use `pair.model` for inference. Read `pair.current` for the active name
  and `pair.versions` for the two registered endpoints. Select the base
  with `None`. Finish inference before switching, or use the
  [batcher](batching.md) to serialize independent requests.
- `pair.use(name, verify=True)` checks the 16-bit checksum and compares
  the other parameters bit for bit, even for a repeated name. A failed
  check after a switch triggers an attempt to restore and verify the
  previous state. If the state is invalid, discard the pair and rebuild
  it from a clean source.
- This CPU layout is in memory only. Keep the base checkpoint and an
  [ordinary archive](archives.md) for restart. For larger collections
  and storage-driven selection of all edges, see the [version graph](graph.md).
