# Group independent requests by weight version

If requests arrive as A, B, A, C, B, A, one worker could change weights before
each request. Looking at those six together lets it run A three times in one
batch, B twice in another, then C once. Starting on the base, that takes **three
version changes instead of six**. Each caller still gets the answer for its own
input. The number of changes alone does not predict end-to-end latency.

## Try it on CPU

This example gives the three versions multipliers of 1, 2 and 3. Each input
is one independent request.

```python
import torch
from mlcodec_versions import VersionStore
from mlcodec_batching import VersionBatcher

model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float16).eval()
store = VersionStore(model)
for value, name in enumerate("ABC", 1):
    store.add(name, {"weight": torch.full_like(model.weight, value)})

@torch.inference_mode()
def predict(model, payloads):
    x = torch.tensor(payloads, device=model.weight.device, dtype=model.weight.dtype)
    return model(x.reshape(-1, 1)).flatten().tolist()

worker = VersionBatcher(store, predict, lookahead=6, max_batch_size=3)
requests = list(zip("ABACBA", range(1, 7)))
assert worker.run(requests) == [1, 4, 3, 12, 10, 6]
assert (worker.switches, worker.batches, worker.requests) == (3, 3, 6)
```

## Scheduling and limits

- Submit pairs of `(version, payload)`. Use `None` for base weights. Each
  window holds at most `lookahead` requests. The current version runs first if
  requested. With the default `route_policy="arrival"`, the others follow
  their first appearance. Within each group the input order stays intact.
  Each callback gets at most `max_batch_size` inputs.
- The worker finishes every group before reading the next window. At most
  `lookahead - 1` other requests in that window can go ahead of any request.
  A busy version in later windows cannot starve an earlier one. Set
  `lookahead=1` to measure an arrival-order baseline.
- `run()` returns a list. `iter_results()` yields one completed window's
  results in arrival order before fetching the next. It buffers that whole
  window, so the first response may wait for several batches. The controls
  limit request counts. Token counts and waiting times can vary. Flush a
  finite queue snapshot on a timer before calling `run()`. A blocking iterator
  could otherwise wait indefinitely to fill the window.
- Counters accumulate across calls. `switches` counts successful changes of
  selected version. A memory-limited store may internally pass through the
  base. `batches` and `requests` count completed callbacks and their inputs.
- `verify=True` checks the weights before each version group, including
  a group that uses the already active model. Checking the current version
  leaves the switch count unchanged. Verification takes extra time.

## Make use of existing direct pairs

For a [bounded cache](cache.md), try
`VersionBatcher(store, predict, route_policy="pairs")`. The batcher tries
to follow direct pairs in the window. It keeps the last group from the
default order so that the next window starts on the same weights. It
accepts a new order only when that order needs fewer passes through the
base. It creates no new pairs and reads no additional requests.

Consider a worker on A with direct pairs A ↔ C and B ↔ D. The cache fits
each separate delta and either direct pair. Every other switch between
versions needs two passes because the endpoint deltas exceed the cache
when combined. A window with groups A, B, C and D can use both shortcuts.

| Policy | Group order | Direct switches | Switches via base | Weight passes |
|---|---|---:|---:|---:|
| `arrival` | A B C D | 0 | 3 | 6 |
| `pairs` | A C B D | 2 | 1 | 4 |

A fused switch also takes one pass. If all endpoints fit, both policies
keep the default order. The same fallback applies to serving policies
with replicas, compact pairs and stores without route information. The
search considers only the distinct groups in a window and takes at most
quadratic time in their count.

Run [the CPU benchmark](../benchmarks/batching.py) with
`python benchmarks/batching.py`. It checks 32 answers from a synthetic
FP16 linear layer against independent outputs in the original request
order. It reports the median time per window and cache counters for
each policy. In this example cache misses increase from three to four
even as weight passes fall. Measure latency on your own workload,
especially when cache misses lead to device transfers.

## Keep a batch on one set of weights

Use a synchronous `infer(model, payloads)` callback. Return one independent
output per input in the same order. Finish generation for every input before
returning. Keep caches separate by request and version. Use one CUDA stream
or ensure all dependent work on other streams has finished. Clone outputs if
they alias mutable weights or scratch buffers.

Batchers on the same store reject overlapping calls during a window. Direct
calls to `store.use()` bypass this guard. Route all inference through the
batcher, avoid weight mutations in callbacks and never reorder dependent turns
of a conversation. A callback failure stops the window and propagates to the
caller. Previously executed work remains done, so check the model state before
retrying. The worker leaves the last selected version active.
