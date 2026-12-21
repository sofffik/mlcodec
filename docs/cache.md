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

print(store.add_pair("shop", "returns"))
store.prepare_pair("shop", "returns")  # select shop and stage the pair
for name in ["returns", "shop", "parts", None]:
    store.use(name, verify=True)
    print(store.cache_info())
assert torch.equal(model.weight.detach().cpu(), base)
store.remove_pair("shop", "returns")
```

## Start a pair with one GPU weight buffer

In 0.2.2 you can build the store on CPU and copy a prepared pair to the
GPU. This helps when serving fits in VRAM but moving an entire model to
CUDA before flattening its parameters would exceed the startup budget.

```python
# base_cpu is an ordinary FP16 or BF16 inference model on CPU.
host = VersionStore(base_cpu.eval())
host.add("a", checkpoint_a)
host.add("b", checkpoint_b)
host.add_pair("a", "b")
host.prepare_pair("a", "b")
store = host.copy_to("cuda")
del host, base_cpu

store.use("b", verify=True)
model = store.model
```

The new model binds its 16-bit parameters directly to views of a single
destination tensor. The copy transfers the current weights and only the
streams already marked resident. An exclusive pair with no other versions
therefore transfers A and the A ↔ B shortcut. Both ordinary deltas stay in
host RAM for returning to the base or leaving the pair. Other resident
versions, registered buffers and changed higher-precision parameters can
still cost extra device memory. Building on CPU needs enough host RAM for
the working model, checkpoints and temporary packing buffers.

The two stores have separate live weights, buffers, cache state and counters.
Treat the shared packed host arrays as immutable. Parameter ties and aliases
to registered buffers are preserved by object identity. Use an ordinary
module that supports Python deepcopy. Custom parameter classes, hooks
capturing the source model, device-specific wrappers and distinct tensors
sharing storage may require custom handling. Create CUDA graphs only after
the transfer, using `store.model` and its final parameter addresses.

## What the cache counts

The default `cache_bytes=None` uploads ordinary deltas at registration.
An exclusive pair can release those copies while it is active. With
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
Switching backward subtracts it. The original deltas remain in host RAM.
Registering a shortcut leaves the model unchanged.

Since 0.2.1, `add_pair(a, b)` defaults to `exclusive=True`. On the first
A ↔ B transition the store releases the two ordinary streams before uploading
the pair. It drops the shortcut when leaving the pair and reloads ordinary
streams on demand. Unrelated streams can remain resident. To avoid a host
upload on the first request, call `prepare_pair(a, b)` after registration.
This selects A and stages the shortcut. Warm up both directions once if the
device also needs to compile Triton kernels. Use `exclusive=False` for the
previous compact shortcut and shared residency policy.

The fast layout picks one code width and stores exceptions directly as int16
values. A Triton switch reads this stream in a single kernel. If a hard byte
limit cannot hold that layout, the store tries the smaller multi-level ladder
before raising a cache error. On CPU the host records remain allocated even
when their device views are released.

A pair adds storage and setup time. Build it for observed frequent transitions
and measure actual switch time. A dense pair can be larger than its inputs.
Remove it when the traffic changes. Building shortcuts for all version pairs
would require a quadratic number of entries.

Save on the base. By default, recreate shortcuts after loading. Use
[`include_pairs=True`](archives.md) to persist them in a 0.3.0 archive.
The residency budget and counters are runtime choices.

## Skip unchanged blocks

A single-level shortcut can skip 1,024-weight blocks whose entire reversible
difference is zero. This only helps when updates are localized. A single
changed value makes its entire block active. A small number of changes
spread across the model can therefore leave every block active.

- `store.add_pair(a, b)` uses `sparse="auto"`. On CPU it selects the
  sparse path if at most half the blocks change and the number of
  contiguous active ranges is at most one per 32 blocks. These are
  conservative heuristics. An empty difference touches no 16-bit weights.
- `sparse=False` keeps the dense path. Use it as a timing control.
- `sparse=True` uses CPU ranges for single-level pairs and requests an
  experimental Triton index when there are blocks to skip. It costs four
  packed-cache bytes per active block. A tight cache drops the optional
  index first. A device without Triton uses the dense PyTorch fallback.
- `store.pair_info()` reports registered pairs including cold ones.
  Since 0.4.0, loading also rebuilds the selected sparse indices.
  `changed_blocks` is `None` for multi-level pairs or when `sparse=False`.
  CPU run metadata is outside the packed stream budget. Extra FP32 values
  still switch independently.

In the FP16 SmolLM2-360M pilot pair, all 353,341 blocks had at least one
change. Automatic selection kept the dense path. Sparse switching on CUDA
has interpreter and compilation tests. Measure throughput on the target
device before enabling it.

### Sparse pairs after reloading

A synthetic CPU test modified 64 contiguous blocks out of 4,096 in an
FP16 pair. It saved the shortcut with `include_pairs=True`, then loaded
it with `mapped=True`. Each median covers 40 alternating switches after
four warmup switches. Both versions used the native extension on one
thread.

| Version | Fresh pair (ms) | Reloaded pair (ms) |
|---|---:|---:|
| 0.3.0 | 0.14517 | 9.11108 |
| 0.4.0 | 0.01258 | 0.01249 |

The old loader lost the CPU ranges. The current loader rebuilds them.
The native implementation also changed between versions. Compare the two
columns within each row to see what reloading costs on this sparse case.
