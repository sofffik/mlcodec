# MLCodec Replay

Record an optimizer update and recover the exact FP32 weights and optimizer tensors later.
Replay stores each gradient, predicts the update with a deterministic C implementation,
then encodes any differences from the optimizer's actual output. A prediction can differ
from the original kernel without losing any bits.

## Install

From the root of the [MLCodec repository](https://github.com/sofffik/mlcodec), run

```bash
python -m pip install ./replay
```

The standalone distribution is `mlcodec-replay`. Import it as `mlcodec_replay`.
It needs NumPy and builds just two native libraries, `fdl4` and `mlreplay`.
Building from source requires a C compiler (Clang or GCC, or Zig on Windows).
The x86-64 build requires FMA. For the PyTorch adapter use your existing PyTorch
installation or install with `python -m pip install "./replay[torch]"`.

The full package exposes the same API through `from mlcodec import replay`.
You only need one installation. Both read and write the same `MLRSTEP1` bytes.
To make a self-contained source distribution for use outside the checkout, run
`python -m build --sdist replay` with the Python `build` package installed.

## Record three updates and restore the second

```python
from pathlib import Path
import torch
import mlcodec_replay as replay

def make_model():
    model = torch.nn.Linear(8, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    return model, opt

run = Path("run-001")
run.mkdir()  # use a fresh directory for each run
model, opt = make_model()
rec = replay.TorchStepRecorder(opt, model.named_parameters())
replay.save_base(run / "base.npz", rec.state(), fsync=True)

for step in range(1, 4):
    opt.zero_grad(set_to_none=True)
    loss = model(torch.randn(16, 8)).square().mean()
    loss.backward()
    rec.before_step()  # after any gradient clipping or unscaling
    opt.step()
    rec.save(run / f"{step:06d}.mlrs", fsync=True)

target = 2
files = (run / f"{i:06d}.mlrs" for i in range(1, target + 1))
state = replay.restore(run / "base.npz", files)
restored, restored_opt = make_model()
replay.apply_state(restored_opt, state, restored.named_parameters())
assert all(s["step"].item() == target for s in restored_opt.state.values())
```

For a long run, write periodic bases using `save_base` and start from the nearest
one before the target. Use explicit consecutive paths, as above. Missing files then
raise an error. A glob can silently skip a file. A step header has no sequence number.
Choose a new output directory when resuming from an earlier step to keep the old history.

## What to save alongside Replay

- Supported optimizers are PyTorch AdamW, Adam with zero weight decay and SGD with or
  without momentum. Use dense FP32 parameters and gradients, fixed parameter groups and
  consistent names. AMSGrad, maximize and differentiable optimizers are unsupported.
- Call `before_step()` and `save()` around one successful update. Omit skipped updates.
  The recorder copies active tensors to the CPU synchronously. Parameters without
  gradients keep their state, even before their first Adam update.
- The base contains weights, moments or momentum buffers, and each Adam counter.
  Each recorded Adam update advances that parameter's counter by one.
  For older bases containing moments without counters, supply the true per-parameter
  `step` arrays before resuming. A file alone cannot recover an arbitrary starting count.
- Restore optimizer settings, model buffers such as BatchNorm statistics, learning-rate
  schedule, gradient scaler, random generator states and data position separately.
  Exact tensor recovery by itself does not guarantee the same future batches or losses.
- Base and step files are written via a temporary file in the destination directory and
  atomic replacement. `fsync=True` flushes the file to disk before replacement.
  Checksum failures raise `DecodeError`. A checksum cannot detect every missing step,
  for example when consecutive updates touch disjoint parameters.

## Inspect or decode with NumPy

`step_info(path_or_bytes)` validates the header and part offsets. On disk it reads only
the header. `load_base(path)` reads a plain NumPy archive with pickling disabled.
`load_step(path_or_bytes, previous)` returns the next state, sharing unchanged tensors
with the previous one. `restore(base_path, ordered_steps)` reads one step at a time.

For a custom training loop, use `scalars` to build each parameter group's constants
and pass the gradients and the observed next state to `encode_step` or `save_step`.
Every tensor has a `w` array. Adam adds `m` and `v` on its first update, and SGD may
use `buf`. Recorder outputs are flat NumPy arrays. An optional Adam `step` is a
one-element float32 or float64 array. Gradient storage uses BF16 only when all
the low 16 bits of every FP32 gradient value are zero.

## Measure on your workload

The repository includes a seeded PyTorch training benchmark. From the source checkout
with PyTorch and NumPy installed, run

```bash
python build_lib.py
python benchmarks/replay_training.py --steps 32 --width 2048 --batch 64
python benchmarks/replay_training.py --steps 32 --width 2048 --batch 64 --bf16
```

For CUDA, add `--device cuda --fused`. The benchmark checks the weights, both moments
and counters for every parameter after every update. It then restores a fresh optimizer
and compares one more update on the same batch.

One Linux x86-64 CPU run with PyTorch 2.5.1, NumPy 2.3.5 and 8,392,704 parameters
produced the following averages in bytes per parameter per step. Both runs matched
bit for bit across 32 updates and the next update after recovery.

| Forward pass | Replay file | Compressed differences | Raw FP32 weights and moments |
| --- | ---: | ---: | ---: |
| FP32 | 3.3692 | 8.3456 | 12 |
| BF16 autocast | 1.3539 | 8.3455 | 12 |

Replay includes the step header. The baseline sums three MLCodec difference streams
per tensor, using zero moments before the first step. Both exclude the initial base.
These are synthetic runs on a two-layer network. The earlier A100 and T4 measurements
used sampled optimizer states. Sizes depend on the gradients and optimizer kernel.

## Licence

Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0. Commercial use requires
a written licence from the author. See LICENSE.md and COMMERCIAL.md in the distribution.
