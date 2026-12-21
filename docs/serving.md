# Spend extra memory on the most frequently requested models

A single worker can serve frequent versions from full copies and route
everything else through one mutable model. The selection happens once during
setup. You decide how much memory to spend on replicas. The policy ranks
versions by visits in your trace and uses the remaining traffic to choose
[direct deltas](cache.md).

Consider the trace **A B A C A B A C A**. With room for one replica, the
worker copies A, which accounts for five of the nine visits. The working model
now sees **B C B C**. It can reuse the B ↔ C shortcut three times without
switching back to A. A visit to A leaves the working weights and their delta
cache untouched.

## Try it on CPU

```python
import torch
from mlcodec_versions import VersionStore
from mlcodec_serving import prepare_serving
from mlcodec_batching import VersionBatcher

model = torch.nn.Linear(64, 64, bias=False, dtype=torch.float16).eval()
model.weight.data.fill_(1)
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

## Budget and behavior

- Use an ordered history of version names, preferably recorded after any
  batching. A visit to `None` counts as a visit to the base. First appearance
  breaks ties. The default `extra_model_bytes=0` leaves every request on
  the working model. No new full copies are made during inference.
- One replica costs the sum of the byte sizes of its parameters and registered
  buffers, including nonpersistent buffers. A tied parameter object counts
  once. `replica_bytes` in the report covers the selected full copies only.
  Budget separately for the working model, packed versions, temporary tensors,
  allocator overhead, unregistered model state, activations and KV caches.
- `max_pairs` and `max_pair_bytes` limit shortcut registration, including
  existing shortcuts. `cache_bytes` on the original store controls resident
  packed streams. The policy keeps all original deltas available. Selecting
  replicas does not shrink those archives.
- The report describes the planning trace. `working_switches` counts changes
  between consecutive entries after removing replica hits. It excludes initial
  placement and any internal transitions through the base. Inspect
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

A popular version may already occur in long runs with very few switches.
Compare memory and latency on a held-out trace with the replica budget set
to zero and then with room for one or more full copies. Rebuild the policy
on an idle worker if traffic changes substantially.
