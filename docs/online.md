# Batch requests as they arrive

`OnlineBatcher` lets multiple callers share one inference worker. A caller
submits a version and payload, then receives a `concurrent.futures.Future`.
The worker collects compatible requests until a batch fills or the oldest
request reaches its waiting limit. A quiet service can answer a single request
without waiting for the next one.

Use [VersionBatcher](batching.md) for finite input windows such as offline
evaluation. Feeding a blocking iterator to a window of 32 can delay the first
request until all 32 arrive. In three local CPU trials with an echo callback
and 32 same-version requests spaced 5 ms apart, the median time from the
first arrival to the first result was 158.02 ms with that window and 5.33 ms
with the timed worker below. This comparison measures scheduling only.
Smaller batches may reduce throughput when inference dominates.

## Try it on CPU

```python
import torch
from mlcodec_versions import VersionStore
from mlcodec_online import OnlineBatcher

model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float16).eval()
store = VersionStore(model)
for name, value in [("sales", 2), ("returns", 3)]:
    store.add(name, {"weight": torch.full_like(model.weight, value)})

def infer(model, payloads):
    x = torch.tensor(payloads, device=model.weight.device, dtype=model.weight.dtype)
    return model(x.reshape(-1, 1)).flatten().tolist()

with OnlineBatcher(store, infer, max_wait_ms=5, max_batch_size=8, max_pending=256) as worker:
    a = worker.submit("sales", 10)
    b = worker.submit("returns", 20, priority=1)
    c = worker.submit("sales", 30)
    assert [f.result(timeout=3) for f in (a, b, c)] == [20, 60, 60]
    print(worker.stats())
```

The same interface accepts a [serving policy](serving.md). Use `None` to
request the original base. Each input must be independent. An async caller
can await `asyncio.wrap_future(worker.submit(name, payload))`.

## Dispatch and backpressure

- The worker dispatches when the oldest waiting request reaches
  `max_wait_ms`, any version reaches `max_batch_size`, the queue fills,
  or shutdown begins. Set `max_wait_ms=0` for immediate dispatch.
- Expired requests take precedence in arrival order. Otherwise the highest
  integer priority wins. Ties favor larger groups, then the running version,
  then arrival order. Each dispatch serves up to `max_batch_size` requests
  on the selected version. Results go to the matching futures.
- The timer limits intentional batching delay. A busy worker, slow callback
  or operating system scheduling can add delay. Active inference finishes
  before the next version starts.
- `max_pending` bounds waiting jobs. One additional batch may be in flight.
  `submit` raises `queue.Full` on overload. Unknown versions or invalid
  priorities raise `ValueError`. The queue rejects new work after closing.
- A queued job can be withdrawn with `future.cancel()`. Once dispatched
  it runs to completion. A timeout on `future.result()` only ends the wait.
- `stats()` reports counts of submitted, waiting (`pending`), running,
  completed, failed, cancelled and rejected requests. Rejections count
  capacity errors. The report also includes `idle`, `closed`, attempted
  batches, successful version switches, lifetime mean and maximum wait,
  and p95 wait over the last 1,024 dispatched requests. Wait ends before
  switching, which is earlier than model execution and token delivery.

## Model ownership and shutdown

Use one worker for an idle eval model. Its callback runs under PyTorch
inference mode and must return one independent output per input, in order.
Finish each generation and keep per-request caches separate. With CUDA the
worker uses the stream current at construction and synchronizes it before
publishing successful results. Finish dependent work on other streams
inside the callback. Keep direct switches and manual model access outside
the lifetime of the worker.

A callback error fails that batch's futures and the worker can receive more
requests. A stateful callback must leave the model safe for further work.
Keep completion callbacks short. Waiting for another result from the same
worker inside a callback can deadlock it.

Use `verify=True` to check the selected weights before every batch, even if
the previous batch requested the same version. Verification adds latency.

Use a context manager or call `close()` to drain accepted jobs and join the
worker. `close(wait=False, cancel_pending=True)` cancels waiting requests
and lets active inference finish in the background. An exceptional context
exit cancels queued jobs and waits for active inference.

Cancelling a future runs its completion callbacks. If a callback raises
`asyncio.CancelledError` or another exception that escapes `Future.cancel()`,
`close(cancel_pending=True)` finishes cancelling the rest of the queue and
notifies all waiters before propagating the first such error. The usual
`wait` setting still applies to active work.
