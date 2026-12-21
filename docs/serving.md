# Spend extra memory where it avoids switches

If one customer sends six requests in a row, the worker only needs to load
that customer's weights once. Two other customers who alternate between
requests can cause many more switches.

Take the trace **A A A A A A B C B C B C**. With room for one full replica,
the worker can handle that version separately. All other requests share
one mutable model.

| Replica policy | Replica | Requests on the working model | Working switches |
|---|---|---|---:|
| No extra model | None | AAAAAABCBCBC | 6 |
| `frequency` | A | BCBCBC | 5 |
| `switches` (default) | B | AAAAAACCC | 1 |

`prepare_serving` picks the version that removes the most switches. If two
versions save the same number, more requests win, then the first appearance
in the trace. The worker repeats this calculation on the remaining trace
for each available slot, stopping when there are no more switches to save.
Each step scores every candidate in time proportional to the number of runs.
Removing a run saves one switch and saves another when the neighbors
merge. For example, removing B from A B A saves two switches.

This greedy rule estimates switching work. Different routes have different
latencies, and several greedy choices can miss a better joint allocation.
Use `replica_policy="frequency"` for the earlier behavior that fills slots
by request count. Both policies choose [direct deltas](cache.md) from the
remaining traffic.

## Try it on CPU

On **A B A C A B A C A**, the default policy copies A. This leaves the
sequence **B C B C** for the working model. One direct B ↔ C shortcut
can serve all three switches. Selecting A leaves the working weights and
cache untouched.

```python
import torch
from mlcodec_versions import VersionStore
from mlcodec_serving import prepare_serving
from mlcodec_batching import VersionBatcher

model = torch.nn.Linear(64, 64, bias=False, dtype=torch.float16).eval()
with torch.no_grad():
    model.weight.fill_(1)
store = VersionStore(model, cache_bytes=1100)

for i, name in enumerate("ABC"):
    weight = model.weight.detach().clone()
    weight.view(torch.int16).flatten()[i::16] += 1
    store.add(name, {"weight": weight})

policy = prepare_serving(
    store,
    history="ABACABACA",
    extra_model_bytes=8192,  # 4,096 FP16 weights, one extra model
    max_pairs=1,
    max_pair_bytes=1100,
)
report = policy.summary()
assert report["replicas"] == ["A"]
assert report["history_replica_hits"] == 5
assert report["working_switches"] == 3
assert report["pair_plan"]["added"][0]["path"] == ("B", "C")

with torch.inference_mode():
    probes = torch.eye(64, dtype=torch.float16)[:3]
    for name in ("B", "A", "C", None):
        policy.use(name, verify=True)
        result = policy.model(probes)
        print(name, result[:, 0].tolist())

    batcher = VersionBatcher(policy, lambda m, xs: m(torch.stack(xs)))
    row = probes[0]
    outputs = batcher.run([("A", row), ("B", row), ("A", row)])
    assert torch.equal(outputs[0], outputs[2])
    assert outputs[0][0] > outputs[1][0]
```

**Read `policy.model` after each selection.** The reference changes on
replica hits. A saved reference to the original model would silently run
the wrong version. The [batcher](batching.md) reads the selected model
for each callback.

## Predict the next request during idle time

Enable `predict_next=True` to learn which request most often follows each
version in the full history. Repeats, replicas and the base all count.
Ties go to the first observed successor. The table stays fixed during
inference. Rebuild the policy with newer history if the traffic changes.

In this separate CPU example, A is followed by B twice and C once.
The worker can stage B's packed weights while it waits for the next request.

```python
import torch
from mlcodec_versions import VersionStore
from mlcodec_serving import prepare_serving

model = torch.nn.Linear(64, 64, bias=False, dtype=torch.float16).eval()
with torch.no_grad():
    model.weight.fill_(1)
store = VersionStore(model, cache_bytes=1300)
for i, name in enumerate("ABC"):
    weight = model.weight.detach().clone()
    weight.view(torch.int16).flatten()[i::16] += 1
    store.add(name, {"weight": weight}, verify=False)

policy = prepare_serving(store, "ABACAB", max_pairs=0, predict_next=True)
policy.use("A", verify=True)
assert policy.predict_next() == {"name": "B", "confidence": 2 / 3, "observations": 3}
result = policy.prefetch_next(min_confidence=0.6)
assert result["status"] == "staged" and policy.current == "A"

for name in "BAC":
    policy.use(name, verify=True)
stats = policy.summary()["prediction"]
assert (stats["hits"], stats["misses"], stats["abstentions"]) == (2, 1, 1)
assert (stats["prefetch_hits"], stats["prefetch_misses"]) == (1, 0)
```

`predict_next()` returns `None` when disabled or when no successor was seen.
A prediction for the base has `name=None` inside the result. Confidence is
the winning fraction in the training history. Check `observations` too,
since a single observation can give a confidence of 1.

`prefetch_next()` is an explicit call on an idle worker. It stages missing
packed streams for the predicted route on the current stream without
changing weights, selecting a model or evicting cache entries. If the worker
is serving a replica, it plans the route from the working model's actual
version. A registered shortcut takes precedence over ordinary deltas.
The default confidence threshold is zero. The result includes the prediction,
a status and the number of packed bytes staged.

With `cache_bytes` set, all needed streams must fit in the available space.
Otherwise the method reports `"cache limit"` and leaves the cache alone.
An unbounded store can retain extra streams after a wrong guess.
A wrong guess can also cost transfer time. Measure on a held-out trace
and call prefetch only when there is time between requests.

`summary()["prediction"]` records live results when enabled. Each successful
`policy.use` scores one prediction from the previously selected version.
The first selection uses the starting model as context. With a batcher,
each selection can cover multiple requests.
`accuracy` excludes abstentions and is `None` until a guess can be scored.
`prefetches` and `prefetch_bytes` count actual staging work. The next
successful selection scores each staged guess as a prefetch hit or miss.
These counters measure prediction quality. Measure end-to-end latency
separately.

## Budget and behavior

- Use an ordered history of version names, preferably recorded after any
  batching. A visit to `None` counts as a visit to the base. The default
  `extra_model_bytes=0` leaves every request on the working model.
  No new full copies are made during inference.
- One replica costs the sum of the byte sizes of its parameters and registered
  buffers, including nonpersistent buffers. A tied parameter object counts
  once. `replica_bytes` in the report covers the selected full copies only.
  Budget separately for the working model, packed versions, temporary tensors,
  allocator overhead, unregistered model state, activations and KV caches.
- `max_pairs` and `max_pair_bytes` limit shortcut registration, including
  existing shortcuts. `cache_bytes` on the original store controls resident
  packed streams. The policy keeps all original deltas available. Selecting
  replicas does not shrink those archives.
- `history_switches` counts changes in the planning trace. `working_switches`
  counts changes after removing replica hits. `switches_saved` gives their
  difference. Both counts exclude initial placement and internal trips
  through the base. Inspect
  `store.cache_info()` for actual packed-stream activity.
- Setup visits the chosen versions, snapshots each eval model and restores the
  starting weights. This may change cache residency and counters. Use an idle
  model that supports Python deepcopy. Avoid hooks referring to the original
  model, custom parameter subclasses and modules that mutate buffers during
  inference. Validate outputs against a full checkpoint before deployment.

Dedicate the store to **one** policy and one synchronous inference owner.
Finish each batch before changing versions. Keep separate request state,
start each request with a fresh attention cache and order all CUDA work on
one stream. Use independent model instances for concurrent generations.

Compare memory and latency on a held-out trace with the replica budget set
to zero and then with room for one or more full copies. Rebuild the policy
on an idle worker if traffic changes substantially.
