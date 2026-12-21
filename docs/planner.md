# Choose shortcuts from a request history

Suppose a service often switches between a shop's sales and returns models.
A direct shortcut lets it read one packed difference on every switch between
them. Ten thousand requests for sales in a row need no switches at all.
The planner counts changes in the order the model actually served them.

## Try it on CPU

This example uses three small versions of a single layer. The same functions
work with a populated GPU store. Supply one history per working model, in
execution order after batching.

```python
import torch
from mlcodec_planner import plan_switches
from mlcodec_versions import VersionStore

model = torch.nn.Linear(64, 64, bias=False, dtype=torch.float16).eval()
with torch.no_grad():
    model.weight.fill_(1)
store = VersionStore(model, cache_bytes=1100)
for index, name in enumerate(["sales", "returns", "parts"]):
    weight = model.weight.detach().clone()
    weight.view(torch.int16).flatten()[index::16] += 1
    store.add(name, {"weight": weight})

history = ["sales", "sales", "returns", "sales", "returns", "parts"]
plan = plan_switches(store, history, max_pairs=1, max_pair_bytes=1100)
print(plan.switches, plan.candidates)
assert plan.switches == 4 and plan.candidates[0].transitions == 3
assert store.current is None and not store.pair_info()

report = plan.apply(store, prefetch=True)
assert report["prefetched"] == ("sales", "returns")
print(report["pair_bytes"])
for name in history:
    store.use(name, verify=True)
print(store.cache_info())
assert store.cache_info()["pair_switches"] == 3
assert store.cache_info()["via_base"] == 1
```

In this example the two ordinary deltas together exceed the device cache.
The direct shortcut fits. The final switch to parts still goes through the base.

## Inspect, then apply

`plan_switches(store, history)` reads metadata and scans the trace once.
Repeated requests for the current version count as zero switches. A `None`
entry means an actual visit to the base. It contributes to the switch count
and prevents the two surrounding versions from forming a pair. The first
entry establishes the starting version. Unknown names raise `VersionError`.

Each `PairCandidate` combines both directions. The planner ranks pairs by
transition count, then by consecutive reuse of the same shortcut, then by
whether the ordinary deltas would need a trip through the base. Otherwise,
the first pair seen wins. `fallback` describes that ordinary route.
`min_transitions` defaults to 2. The shortlist includes at most twice
`max_pairs` entries, capped at the number of registered versions. This leaves
room for a rejected trial without packing every possible pair. Counting the
history takes space proportional to the number of distinct observed pairs.

`plan.apply(store)` tries the shortlisted pairs in order and registers
accepted shortcuts with `exclusive=True`. The active version and device
residency stay unchanged. A trial must fit the cache and remaining host
budget, and its packed stream must be smaller than the two ordinary streams
together. The report contains `added`, `skipped` with reasons, `prefetched`,
`pair_count` and `pair_bytes`. The last two count **all** registered shortcuts.

- `max_pairs` defaults to 2. `max_pair_bytes` defaults to `store.memory_bytes()`,
  the total size of the ordinary packed deltas. Both caps include existing
  shortcuts, even cold ones. Applying a plan leaves them intact, including
  when they already exceed a cap. To retire one, call `store.remove_pair(a, b)`.
- The host budget covers retained packed shortcut streams. The two original
  deltas stay available. Allow extra RAM for trial packing, metadata and
  temporary arrays. The separate `cache_bytes` limit controls device streams.
  See [cache accounting](cache.md) for exclusions.
- `prefetch=True` explicitly calls `store.prepare_pair` for the highest-ranked
  registered shortcut in the shortlist. It keeps the current endpoint if
  possible. Otherwise it selects the first endpoint seen in the history.
  Prefetch can change live weights and evict other streams. Serialize updates
  with inference and use one ordered stream per working model.

## When to replan

Replay a representative trace and measure switch latency and time to first
token. Transition counts and packed bytes are heuristics. Entering or leaving
an exclusive pair can require uploads. A frequent pair with little consecutive
reuse may slow the service. Replan as traffic changes and after adding versions
or changing the cache limit. Remove obsolete shortcuts explicitly.

If a shortcut is absent, `store.use` continues to choose the ordinary fused
route or the two-step route through the base. The existing packer can store
a dense 16-bit delta when compression would cost more. Use the [serving policy](serving.md)
to spend a separate budget on resident full models. These decisions apply to
one worker. Validate latency separately on the target hardware.
