# Store related checkpoints as a tree

A shop may fine-tune a model once and then update a few rows every week.
All weekly versions share the first large change. Storing each version as
a direct difference from the original can repeat that change many times.

`VersionGraph` is an experimental CPU inference option. It stores the
original base as one working model and connects all versions by a minimum
spanning tree of reversible weight differences. A switch walks the unique
path from the current version to the target. Adjacent checkpoints can be
one step apart. Distant ones can take several complete weight passes.

## Try four checkpoints on CPU

The following synthetic example has 65,536 FP16 values. All four versions
share a shift of 32 bit-pattern steps from the original. Each later version
changes 32 more values by one step.

```python
import torch
from mlcodec_versions import VersionStore
from mlcodec_graph import VersionGraph

torch.set_num_threads(1)
model = torch.nn.Linear(256, 256, bias=False, dtype=torch.float16).eval()
with torch.no_grad():
    model.weight.fill_(1)
store = VersionStore(model)

for i, name in enumerate("ABCD"):
    w = model.weight.detach().clone()
    bits = w.view(torch.int16).flatten()
    bits.add_(32)
    bits[:32 * i].add_(1)
    store.add(name, {"weight": w})

graph = VersionGraph.from_store(store)
assert graph.best_base == "B"
assert graph.path(None, "D") == (None, "A", "B", "C", "D")
assert graph.memory_bytes() == 91172
print(graph.summary())

# Release the original working model and its redundant deltas.
del store, model, w, bits
graph.use("D")
assert graph.model.weight.view(torch.int16).flatten()[95].item() == 15393
graph.use("C")
assert graph.model.weight.view(torch.int16).flatten()[95].item() == 15392
graph.use(None)
assert torch.all(graph.model.weight == 1)
```

| Representation | Packed bytes for all five nodes |
|---|---:|
| Original base with four direct deltas | 263,168 |
| Direct deltas centered on B, including the original base | 91,180 |
| Minimum spanning tree | 91,172 |

The tree saved 65.36% of the original packed bytes in this example. Most
of that saving was available by changing the center alone. The working
model, full copies of changed non-16-bit parameters, Python metadata,
temporary arrays and optional shortcuts are outside these totals. A
smaller tree can increase latency. Measure the actual request order before
using it for an interactive service.

## How the graph chooses edges

For versions `a` and `b`, let `d_a` and `d_b` be their ordered integer
differences from the same base. The direct edge is
`(d_b - d_a) mod 65536`. Traversing it in reverse subtracts the same
difference. The signed 16-bit minimum also wraps to itself on reversal.
These operations preserve every FP16 and BF16 pattern, including signed
zeroes and NaNs.

The cost of each edge is the size of its packed codes, block offsets and
literal tail. Reversing an edge has the same cost because each code range
is symmetric. The graph shares existing packed base edges. For other
edges it counts exceptions in chunks, includes partial bytes at each
level and packs only the selected edges. Identical 16-bit weights can use
an edge of zero bytes even when higher-precision parameters differ.

For a set of nodes with edge costs `c(i, j)`, the recommended center
minimizes the sum of costs from one node to every other node. This is
the medoid for the chosen costs. `graph.best_base` names that node.
A value of `None` means the original base. Every version and the original
base participate in this calculation. Ties prefer the original base,
then registration order. The recommendation does not rewrite the source
archive. The live graph always uses Prim's minimum spanning tree, whose
objective is the sum of its selected edge costs.

## Scope and limits

- Building a graph from `k` versions scans `k * (k - 1) / 2` candidate
  pairs. Candidate metadata grows linearly because only the cheapest
  incoming edge for each unvisited node is retained. The original store,
  new edges, decoder scratch and CPU model coexist during construction.
- The default cap is 32 registered versions. Select a subset with
  [`VersionStore.load(..., names=...)`](archives.md) or explicitly
  raise `max_versions` after estimating the work.
- The source must support the same model copy rules as
  [`VersionStore.copy_to`](cache.md). The graph starts on the original
  base and leaves the source's active version unchanged. Retained root
  edges can share immutable source arrays. Keep any mapped files intact
  for the lifetime of the graph.
- Read the active model through `graph.model`. Only one inference owner
  may use it at a time. Finish generation before switching. The default
  `graph.use(name, verify=True)` checks the target 16-bit checksum.
  Changed higher-precision parameters are restored directly from full
  copies at the endpoint. Their payload bytes appear in
  `graph.summary()["extra_bytes"]`.
- This is an in-memory CPU tree. Rebuild it from the ordinary archive on
  restart. Its storage objective excludes access frequency, device
  transfers and inference latency. For GPU service with frequent hot
  pairs, see the [serving policy](serving.md).
