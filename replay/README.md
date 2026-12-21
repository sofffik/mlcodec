# MLCodec Replay — Time Travel for Neural Networks

Record a training run, inspect any saved step and try a different update without losing
the original trajectory. Recover the exact FP32 weights and optimizer tensors later.
For each delta, Replay stores the gradient, predicts the update with a deterministic C implementation,
then encodes any differences from the optimizer's actual output. A prediction can differ
from the original kernel without losing any bits.

[Open the GPU experiment in Google Colab](https://colab.research.google.com/github/sofffik/mlcodec/blob/033132eb7b8f2fc2f7dc560235389a85a1929e3f/replay/Replay_Colab.ipynb) · [Notebook source](Replay_Colab.ipynb)

For a multi-step comparison with **Replay 0.5.0**, try the
[exploration notebook](Replay_Explore.ipynb) or run
`python -m mlcodec_replay.explore_demo` locally. See [the API example](#compare-training-branches).
The existing GPU benchmark stays pinned to 0.4.0 and 0.3.0 for reproducibility.

The notebook trains a second model with plain AdamW on identical batches and checks
every weight, moment and counter against both models. It reports bytes for gradients,
corrections and headers, times a full restore, then verifies a branch and rollback.
The notebook compares 0.4.0 and 0.3.0 with plain AdamW, synchronous and
background recording in both orders on the same machine. Times include
waiting for the last write. Each recorded file must match the reference step
byte for byte. It also measures prediction error at three learning rates
with `what_if()` and checks the predictions against the available branches.
CPU runs are labeled separately.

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

## Try a branch and a rollback

With PyTorch installed, run `python -m mlcodec_replay.demo`. It trains a small CPU model,
reopens the history, changes the learning rate on a branch, rolls back and checks that the
original update is reproduced bit for bit. To keep a longer run for inspection, use

```bash
python -m mlcodec_replay.demo --steps 15001 --path demo-run
```

## Record and revisit training

`Replay.record()` calls `optimizer.step()` exactly once. Use it in place of that call,
after backward and any gradient clipping. The following example uses the same final
batch to isolate the effect of a change in the learning rate.

```python
import torch
from mlcodec_replay import Replay

torch.manual_seed(7)
model = torch.nn.Linear(8, 2)
opt = torch.optim.AdamW(model.parameters(), lr=0.001)
run = Replay.create("experiment", opt, model.named_parameters())

def train(batch):
    opt.zero_grad(set_to_none=True)
    model(batch).square().mean().backward()
    return run.record()

for _ in range(3):
    batch = torch.randn(16, 8)
    train(batch)

print(run.diff(2, 3)["tensors"]["weight"]["w"])
state = run.restore(step=2)
run.branch(step=2, name="slower")
opt.param_groups[0]["lr"] = 0.0001
train(batch)
print(run.diff(3, 3, other_branch="main")["changed"])

backup = run.rollback()      # back to step 2, including its learning rate
train(batch)                 # repeat the original step 3
assert run.diff(3, 3, other_branch="main")["changed"] == 0
print(run.branches())        # main, slower and the saved alternative
run.checkout(backup)         # return to the alternative update
```

Reopen a saved history with `Replay.open("experiment", opt, model.named_parameters(), branch="main")`.
This immediately loads the branch tip into the supplied optimizer. For inspection without
PyTorch, `Replay.open("experiment")` returns a handle that can restore NumPy states or
compare steps without modifying a live model.

| Operation | Result |
| --- | --- |
| `run.record()` | Update once and return the committed step number. Requires gradients and the current branch tip. |
| `run.restore(step=15000)` | Load the selected state. With a live optimizer, replace its parameters, moments, counters and saved group settings, then clear gradients. Omit the step to return to the tip. |
| `run.diff(15000, 15001)` | Count changed weights and report each tensor's changes. Pass `other_branch=` to read the second step from another branch. Does not move the cursor. |
| `run.what_if(step=15001, lr=0.006)` | Preview one recorded gradient update at another learning rate. Return a NumPy state without moving the cursor or writing a branch. |
| `run.explore(step=15000, learning_rates=rates, horizon=100, train_step=train, evaluate=score)` | Train each candidate for 100 new updates, score it and return the best branch name and all trials. |
| `run.branch(step=15000, name="trial")` | Create and switch to a branch. Defaults to the selected step and a generated name. Returns the name. |
| `run.rollback()` | Move back one update from the branch tip, or pass an earlier `step=`. Returns a backup branch name for the complete former history. |

`run.step` is the selected position, `run.head` is the latest recorded step on `run.name`.
After restoring an older step, branch there to continue, or use `run.restore()` to go back to
the tip. A stale writer or an update outside Replay is rejected before recording.

Diff totals count just weights. Within `report["tensors"][name]`, each part reports
`status`, `total`, `changed`, `max_abs` and `mean_abs`. Counts compare bits, including NaN
payloads and signed zeros. Magnitudes use only finite pairs, including unchanged values.
A newly initialized moment is marked `added` and has no comparable magnitude.
When the two histories share a base and some updates, `diff` decodes their common
files once. It checks the index on both paths and verifies each distinct endpoint.

### Try another learning rate without a second backward pass

Replay 0.5.0 can also open histories recorded by 0.3.0 and 0.4.0. Use the example above to
create `experiment`, then compare three versions of the third update on the same
held-out inputs. The reader only needs NumPy and the Replay native libraries.
The evaluation below uses a separate PyTorch model.

```python
import torch
from mlcodec_replay import Replay, apply_state

reader = Replay.open("experiment", branch="main")
probe_model = torch.nn.Linear(8, 2).eval()
probe_opt = torch.optim.AdamW(probe_model.parameters())
x = torch.randn(64, 8, generator=torch.Generator().manual_seed(123))
for rate in (0.0001, 0.001, 0.003):
    candidate = reader.what_if(step=3, lr=rate)
    apply_state(probe_opt, candidate, probe_model.named_parameters())
    with torch.no_grad():
        print(rate, probe_model(x).square().mean().item())
```

- `step=3` starts at step 2 and reuses the gradient saved by step 3. The scalar
  `lr` must be finite and nonnegative. It is applied to every parameter group.
  Parameters that had no gradient keep their previous state.
- Replay verifies the parent, the actual recorded update and its corrections.
  Groups whose learning rate is unchanged retain the exact recorded bits.
  For a changed group the deterministic CPU recipe predicts the new update
  without carrying over the old correction. Optimizer hooks are not rerun.
  Floating-point rounding can differ from a real update on another backend.
  If saved settings disagree with the recorded recipe, the preview is rejected.
- Full checkpoints store state only. The initial point and periodic full
  checkpoints therefore have no gradient to preview. For short experiments
  use `checkpoint_interval=0` at creation to keep every update as a delta.
  A full checkpoint can still be the starting point for the next update.
- A preview has the same array layout as `restore()`. It leaves files, gradients,
  optimizer settings and the selected step alone. To train beyond a changed
  update, branch at the preceding step and recompute gradients on that branch.
  The original future gradients belong to the original trajectory.

### Compare training branches

A learning rate that helps on one update can hurt after several more.
`what_if(step=12, lr=...)` previews the update **from 11 to 12**.
`explore(step=12, horizon=100, ...)` starts **after 12** and records
steps 13 through 112 with fresh gradients on each branch. It can start
from a full checkpoint too.

Run the complete CPU example with PyTorch and a new or empty directory.

```bash
python -m mlcodec_replay.explore_demo --horizon 100 --path lr-study
```

The following example continues from the `experiment` history created above.
It reopens the original branch, prepares a fixed validation set and generates
the same training inputs for each step from the absolute step number.

```python
import torch
from mlcodec_replay import Replay

model = torch.nn.Linear(8, 2)
opt = torch.optim.AdamW(model.parameters(), lr=0.001)
run = Replay.open("experiment", opt, model.named_parameters())
validation = torch.randn(128, 8, generator=torch.Generator().manual_seed(91))

def train_step(number):
    x = torch.randn(16, 8, generator=torch.Generator().manual_seed(1000 + number))
    model(x).square().mean().backward()

def evaluate():
    return model(validation).square().mean().item()

result = run.explore(
    step=3, learning_rates=[0.001, 0.002, 0.004, 0.006],
    horizon=100, train_step=train_step, evaluate=evaluate,
)
for trial in result.trials:
    print(trial.lr, trial.score, trial.branch)
print(result.best_lr, result.best_score)
run.checkout(result.best_branch)
assert run.step == 103
```

- Use a handle bound to a PyTorch optimizer and call between training steps.
  Replay clears gradients before `train_step(number)`, then invokes `record()`
  once. The callback computes gradients, including any clipping. Leave the
  optimizer update, learning rate and recording to Replay. Each candidate
  sets one fixed learning rate across all groups.
- Alternatively, pass `batches=iter(loader)` and define
  `train_step(number, batch)`. Replay consumes exactly `horizon` batches once
  and deep-copies each for every trial, including tensors. This needs memory
  proportional to the number of batches. For large datasets, fetch the same
  data by step number inside the one-argument callback instead.
- `evaluate()` runs once per branch under `torch.no_grad()` after the last
  update. Return a real scalar. The lowest finite score wins by default.
  Use `mode="max"` for higher-is-better metrics. Ties favor the earliest
  candidate. Nonfinite scores remain visible but cannot win. If none are
  finite, the call raises `ValueError`.
- Trials share the verified history through the starting step. Each new
  update is committed synchronously. Budget disk space for one full
  continuation per candidate, including periodic checkpoints. Already
  committed work remains available through `branches()` if a callback fails.
- The active branch and cursor stay selected. Replay restores the caller's
  weights, gradients, optimizer state, parameter groups and default Python,
  NumPy, torch CPU and participating CUDA random generators on exit. Each
  trial starts with the same random states from this call. Earlier training
  RNG states are outside the history. Avoid concurrent access to these
  generators and live model during exploration.
- Use stateless callbacks or manage other state yourself. Module training
  modes, BatchNorm running statistics, custom generators, data iterators,
  schedulers and external side effects are outside Replay. Use a fixed
  validation set separate from the final test set. Deterministic execution
  also depends on the backend and kernels.

### Record in the background

Use one trainer thread for each history handle. Start at the branch tip.

```python
with run.async_writer(max_pending=2) as writer:
    for batch in batches:
        opt.zero_grad(set_to_none=True)
        model(batch).square().mean().backward()
        live_step = writer.record()  # includes optimizer.step() exactly once
    durable_step = writer.flush()   # leaving the context also waits
assert run.step == durable_step
```

The trainer takes CPU snapshots and runs the optimizer. One background
writer publishes steps in order. With at least two queue slots and a spare CPU
worker, Replay can compress the next large delta while the writer syncs the
preceding one. Neither worker touches live tensors. The next forward and
backward passes can overlap this work. The queue includes the write in
progress. At capacity, `writer.record()` waits before updating the optimizer.
Start with a limit of one or two. Each pending dense AdamW update can retain a
full gradient and optimizer snapshot in host memory, in addition to the preceding
state and temporary buffers. Neighboring jobs share their common snapshot.
A compressed payload can also remain in memory until its turn to commit.

- `writer.step` tracks the latest accepted update. `writer.committed_step` and
  `run.step` track completed commits. `writer.pending` counts unfinished writes.
- `writer.flush()` waits for every queued step and returns the committed number.
  Use it before marking related external training state as saved. Context exit
  drains accepted updates even if the training loop raises.
- On a write failure the worker discards queued successors. The next
  `writer.record()`, `writer.flush()` or context exit raises the error and restores
  live parameters, optimizer state and saved group options to the last successful
  commit. Leave the failed context before retrying. Rewind any external data
  loader, RNG and scheduler state yourself.
- An abrupt process stop can lose up to `max_pending` accepted updates. Reopen
  with `Replay.open` to resume from the committed index. Unpublished files are
  ignored. Keep synchronous `run.record()` if every returned step must be durable.
- Exit the writer before calling `run.record()`, `restore`, `diff`, `what_if`, `explore`, `branch`,
  `checkout` or `rollback`. A separate reader can inspect the committed history.
  Use only one writer per branch. A competing commit is detected at publication.

From a checkout, compare the three training modes with the same model and inputs.
The benchmark verifies every recorded step against plain AdamW. Elapsed time
includes queue stalls and final shutdown. Add `--device cuda` to test a GPU.

```bash
python benchmarks/replay_async.py --steps 12 --width 1024 --max-pending 2
```

### Storage and recovery

- Use a new or empty local directory. The initial state is step zero unless you pass
  `start_step=` to label an existing state. The label is independent of Adam counters.
- `checkpoint_interval=100` writes a full NumPy base every hundred updates. A restore then
  needs at most 99 deltas. Set it to zero to keep just the initial base. The default
  trades disk space for bounded recovery time.
- Copy the entire directory while recording is stopped. The SQLite index maps branch
  names and step numbers to files in `objects/`. A branch copies only index entries.
  Steps are written and synced before their index transaction commits. A failed
  synchronous write restores the pre-update tensors and clears gradients. Recompute
  the batch to retry.
- The high-level API computes a checksum of every committed state and synchronizes
  disk writes. Between synchronous calls, Replay keeps one private CPU snapshot
  (about 12 bytes per parameter for initialized FP32 AdamW). It checks the parent
  index entry and compares every live tensor bitwise against this snapshot.
  On CPU, this comparison borrows tensor storage only until the update starts.
  After a restore, the next record checks a fresh copy against the saved digest.
  GPU tensors still need a CPU transfer. Time and memory depend on the full model.
  For snapshots of at least 8 MiB, Replay can compute the new checksum while encoding
  a delta if the codec has a spare CPU worker. Pass `threads=1` to keep both serial.
  The benchmark below measures the lower-level codec, excluding this history management.
- Use the same optimizer class, execution modes, names, original shapes and parameter
  groups when reopening. Group settings include numeric learning rates, weight decay
  and relevant Adam or SGD coefficients. Tensor-valued learning rates and training
  loops requiring optimizer closures or a separate scaler step need a custom adapter.

### Measure one update

After `backward()`, replace the usual `run.record()` call for any step of interest.

```python
step = run.record(profile=True)
print(step, run.last_record_ms)
```

The report contains elapsed milliseconds on the calling thread. The nine intervals
sum to `total`. A subsequent recording attempt clears the report. Failed and
unprofiled updates leave it set to `None`. Timings never enter the history files.

| Interval | Work included |
| --- | --- |
| `preflight` | Validate layout, lock the index and check the branch tip |
| `capture` | Copy gradients and obtain the current state on CPU |
| `verify` | Compare bits with the private snapshot or verify the previous checksum |
| `update_snapshot` | Run the optimizer and copy its new state to CPU |
| `prepare` | Build the prediction recipe and check inactive tensors |
| `encode` | Predict and compress a delta, zero on full checkpoint steps |
| `checksum_outside_encode` | New-state checksum work and thread management outside encoding |
| `write` | Allocate an index node, write the payload and sync the file and directory |
| `commit` | Publish the step, commit and close the database |

The checksum can run concurrently with encoding. Overlap counts only in `encode`.
There are no additional CUDA barriers. Earlier GPU work can show up in `capture`.
Synchronize before recording for an isolated measurement. Measure a complete
iteration separately to assess the effect on training throughput.

## Low-level step files

For direct control over paths and optimizer calls, use `TorchStepRecorder` and the
module-level `restore(base_path, steps)`. These functions stay compatible with existing
`MLRSTEP1` files. They do not create a history index.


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

### Where the bytes go

`step_stats` reads just the validated index of an existing step, including steps
written by 0.2.0. It accepts either a path or encoded bytes.

```python
stats = replay.step_stats(run / "000001.mlrs")
print(stats["kind"], stats["gradient_values"], stats["corrections"])
assert stats["total_bytes"] == (
    stats["gradient_bytes"] + stats["correction_bytes"] + stats["header_bytes"]
)
```

`parameters` counts updated values. `gradient_values` splits that count by the
storage type of each gradient tensor. `corrections` gives compressed byte counts by
part, including stream headers even for a perfect prediction. Use `load_step` to
verify the payload against its previous state. To measure the cost of a whole run,
also count independent bases and the SQLite index.

## What to save alongside Replay

- Supported optimizers are PyTorch AdamW, Adam with zero weight decay and SGD with or
  without momentum. Use dense FP32 parameters and gradients, fixed parameter groups and
  consistent names. AMSGrad, maximize and differentiable optimizers are unsupported.
- With the low-level recorder, call `before_step()` and `save()` around one successful update. Omit skipped updates.
  The recorder copies active tensors to the CPU synchronously. Parameters without
  gradients keep their state, even before their first Adam update.
- The base contains weights, moments or momentum buffers, and each Adam counter.
  Each recorded Adam update advances that parameter's counter by one.
  For older bases containing moments without counters, supply the true per-parameter
  `step` arrays before resuming. A file alone cannot recover an arbitrary starting count.
- Save model buffers such as BatchNorm statistics, learning-rate scheduler state, gradient
  scaler, random generator states and data position separately. With low-level step files,
  save optimizer settings separately as well.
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
