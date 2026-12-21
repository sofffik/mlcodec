# Switching later layers during inference

A sequential model only needs the first layer's new weights to start a request.
While that layer computes, another CUDA stream can update the next layer. This
experiment measures whether the work overlaps enough to improve the **first
forward after switching**. It keeps every packed delta on the device. It does
not transfer layers from disk or host RAM during the forward.

## Try a small model

Install the package, then run the example on CPU or CUDA.

```python
import torch
from torch import nn
from mlcodec_streaming import LayerStreamer

device = "cuda" if torch.cuda.is_available() else "cpu"
model = nn.Sequential(
    nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 32)
).half().eval().to(device)

# Use independent snapshots. A state_dict() alone shares live parameter storage.
state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
state["0.weight"][0, 0] = 1
state["2.weight"][0, 0] = -1

runner = LayerStreamer(model)
print(runner.add("candidate", state))
x = torch.ones(16, 64, dtype=torch.float16, device=device)
serial = runner("candidate", x, overlap=False)
runner.use(None)
streamed = runner("candidate", x)
torch.testing.assert_close(streamed, serial, atol=0, rtol=0)
runner.use(None)
```

## How the streams cooperate

1. The update stream waits for the previous inference to finish. Each weighted
   stage has a separate `VersionStore`, so updating one stage leaves earlier
   stages unchanged.
2. After switching a stage, the update stream records a CUDA event. The compute
   stream waits for that event before the stage reads its weights.
3. The host queues the next weighted stage's update before launching the current
   forward. The GPU can run the operations together if it has capacity.
4. The compute stream joins outstanding updates even when a layer raises. The
   construction stream waits for the caller's submitted work before another
   request can reuse the weights.

The wrapper rejects concurrent entry. A synchronous forward error triggers a
return to the previous version. A failed in-place switch can leave partially
written weights. Discard the wrapper and reload a fresh base after such an
error. As with other CUDA code, an asynchronous device fault may only surface
at synchronization. Treat that worker as failed.

## Supported models and requests

- Use a plain, eval-mode `nn.Sequential` with independent children that take
  one input and return the next stage's input. A stage can be a nested block.
  Keep all parameters and buffers on one device. Each stage with parameters
  needs at least one FP16 or BF16 parameter. Group an FP32 normalization layer
  with its preceding half-precision projection if needed.
- Shared storage, tied weights and hooks on the outer container are rejected.
  Children must read only their own weights. Cross-stage references, hidden
  caches, model mutation and custom graphs need their own dependency handling.
  This wrapper does not automatically convert a transformer or vLLM worker.
- Register complete state dicts on the construction stream with the base active.
  Persistent buffers must match. Move the model to its final device and dtype
  before construction. Give the wrapper exclusive control of the model.
- Submit inputs ready on the caller's stream. Consume the output there or order
  the consuming stream explicitly. Keep the wrapper alive for all requests.
  CPU calls switch all stages before inference. Repeated requests for the same
  version skip the switch.

## Measure the tradeoff

From a checkout with the package installed, run the following commands.

```sh
python -m pytest -q -rs tests/test_layer_streaming.py
python benchmarks/streaming.py --device cpu --width 128 --repeats 3
python benchmarks/streaming.py --device cuda --layers 8 --width 2048 --batch 256 --repeats 25 --output streaming.json
```

The benchmark alternates synthetic FP16 checkpoints A and B on the same input.
It warms up both directions, verifies every parameter against a full load and
compares every output with the reference. Timing includes the switch, forward
and GPU synchronization. Validation and initial packing are outside the timer.
CPU results cover the first two modes only.

| Mode | Work measured |
|---|---|
| `whole` | One model-wide store switches all parameters, then runs the model. |
| `serial` | Per-stage stores switch in order, then inference starts. |
| `overlap` | CUDA events let inference begin before all later stages are ready. |

Compare `overlap` against **both** baselines. Splitting a model adds launches and
changes compression boundaries. Two concurrent kernels can compete for bandwidth.
If the extra scheduling overhead exceeds the time hidden by overlap, a single
model-wide store may still win. Record the device, p50, p95 and peak allocated
bytes for the batch sizes you actually serve. These measurements cover a forward
on a synthetic MLP. Application queueing and token generation are separate costs.
