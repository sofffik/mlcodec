# A bounded cache and a shortcut for frequent switches

Use a cache when the deltas together exceed your device budget. Add a direct
pair when the same two versions repeatedly follow one another. These controls
are independent. Both preserve exact 16-bit weight patterns.

## Run the example

```python
import torch
from mlcodec_versions import VersionStore

device = "cuda" if torch.cuda.is_available() else "cpu"
model = torch.nn.Linear(256, 128, bias=False, dtype=torch.float16, device=device).eval()
base = model.weight.detach().cpu().clone()
store = VersionStore(model, cache_bytes=2 * base.nbytes)
for name, stride in [("shop", 13), ("returns", 17), ("parts", 23)]:
    w = base.clone()
    w.view(torch.int16)[:, ::stride] += 1
    print(store.add(name, {"weight": w}))

store.use("shop")
print(store.add_pair("shop", "returns"))
for name in ["returns", "shop", "parts", None]:
    store.use(name, verify=True)
    print(store.cache_info())
assert torch.equal(model.weight.detach().cpu(), base)
store.remove_pair("shop", "returns")
```

## What the cache counts

The default `cache_bytes=None` keeps every packed delta on the device. With
a positive byte limit, the store keeps the host copies and uploads deltas as
needed. It evicts the least recently used packed stream first. Hits and misses
refer to stream accesses. One switch may access two streams. Initial checks
in `add()` and `load()` also warm the cache.

| Situation | Action |
|---|---|
| Both normal deltas fit | Touch the source first, load the destination, then switch directly. |
| Only one normal delta fits at a time | Undo the source first, evict it if needed, and load the destination. The `via_base` counter increases. |
| A pair shortcut is registered | Use its one packed stream, forward or backward. Neither regular delta needs to be resident. |
| One newly registered delta alone exceeds the limit | Reject registration with `VersionError`. |

`cache_info()["resident_bytes"]` counts resident packed streams, including
shortcuts. `packed_bytes` counts all stored streams. `memory_bytes()` preserves
the original meaning, the sum of ordinary packed version sizes. In bounded
mode changed FP32 extras stay on the host and are copied to the active model
as needed. The limit excludes working weights, base FP32 copies, decoder
scratch space, host copies, activations, allocator reservations and KV caches.
Use one owner and one ordered CUDA stream per model. CPU mode exercises the
same policy with shared host storage.

## What a pair shortcut costs

The ordinary fused path reads two packed deltas and uses one pass over the
weight buffer. A shortcut stores the signed 16-bit difference
`(delta_B - delta_A) mod 65536`. Switching forward adds that difference.
Switching backward subtracts it. The original deltas remain available for
other transitions and for restoring the base. Preparing a shortcut does not
change the active weights.

A pair adds storage and setup time. Build it for observed frequent transitions
and measure actual switch time. A dense pair can be larger than its inputs.
Remove it when the traffic changes. Building shortcuts for all version pairs
would require a quadratic number of entries.

Save the store on the base as usual. Shortcuts, counters and the residency
budget are runtime choices. Recreate them after loading with
`VersionStore.load(model, path, cache_bytes=...)`. The archive stays compatible
with MLCVERS1 readers.
