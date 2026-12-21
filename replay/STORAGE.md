# Storage and recording policies

Replay 1.1 keeps the same per-step codec and can read 1.0 histories.
Opt into a new storage policy at creation. The policy follows the history
on reopen, fork, search and compaction.

```python
from mlcodec_replay import Replay, TrainingState

run = Replay.create("run", optimizer, model.named_parameters(),
                    training=TrainingState(model), adaptive=True,
                    checkpoint_interval=100, max_chain_bytes=256 << 20)
print(run.storage())
```

## What changes with adaptive storage

- For FP32 gradient streams use the fast codec profile. For BF16 gradients
  and correction streams where a sample matches the prediction at least
  half the time, use the compact profile. The sample only affects the
  choice of lossless codec. The full gradient and corrections are encoded.
- Sample the largest array at a full checkpoint. A sample compressing below
  80% of its original byte count selects compressed NumPy storage.
- Compare candidate duplicate delta payloads byte for byte, including the
  gradient. Identical files are hard-linked when supported. Store independent
  node IDs, metrics and settings. A filesystem without hard links falls back
  to ordinary files. Never edit an object in place. A damaged shared file
  affects every link to it.
- With `TrainingState`, separate the typed header from dense data. Split
  both into blocks of up to 8 KiB, store each distinct block once, and use
  DEFLATE only where it saves space. Each step refers directly to its
  blocks. Readers check the index and block digests during restoration.
  Adaptive training metadata requires a 1.1 reader. Keep older tools away
  from a history created with these options.

The default profile remains unchanged. Increasing compression can increase
CPU work or index overhead, especially for short histories and very small models.

## Independent restore points

`max_chain_bytes` is a limit on the sum of encoded deltas after one full
checkpoint. An update crossing this limit becomes a new independent full
checkpoint. It has no gradient for `what_if`. The regular checkpoint interval
also applies. Set the interval to zero to use only the byte threshold.
This limits the amount of delta data required for an individual restore.
For a total disk budget, use [retention](RETENTION.md).

Retrieve several snapshots at once without moving the live model.

```python
states = run.restore_many([20, 30, 120, 121], workers=2)
print(states[20].keys())
```

Each independent checkpoint range is a separate unit of work. Steps that
share a base decode the prefix once, in order. Results are private NumPy
arrays, keyed by absolute step. Budget RAM for all requested states plus
working memory for each concurrent decoder.

## Commit groups

Ordinary `record()` publishes every update individually. To reduce transaction
overhead, explicitly commit short groups together.

```python
for batch_group in groups_of_batches:
    with run.grouped_writer() as writer:
        for x, y in batch_group:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            writer.record(metrics={"loss": loss.item()})
```

`writer.step` advances immediately. Independent readers see the new steps
only after successful context exit. The group owns a SQLite write transaction
throughout, so keep it short. An exception rolls back the entire group and
restores the initial optimizer snapshot after any attempted update. Bind
`TrainingState` to recover registered state such as model buffers and RNGs.
If the process crashes, every step in the unfinished group can be lost.
Payloads without committed index entries can remain on disk. Compact to
a new location to keep only the selected history. Group commit is synchronous
and cannot be combined with a guard or background writer on the same handle.

## Inspect usage

```bash
mlcodec-replay storage run
mlcodec-replay events run
mlcodec-replay compact run --branch main --keep-last 20 --max-bytes 67108864 -o last-20
```

`disk_bytes` is the sum of the SQLite file and distinct object file lengths,
including orphaned objects. It excludes filesystem allocation slack, transient
journals and unrelated files. `raw_bytes` sums the uncompressed weights and
optimizer tensors once per unique recorded node, before deduplicating files.
For legacy rows without sizes Replay estimates this using 12 bytes per Adam
parameter or 4 bytes per SGD parameter and sets `estimated=true`.
`ratio` divides raw tensor bytes by disk bytes including the index and context.
Values below one mean that the history costs more space than those raw arrays.
`shared_nodes` counts nodes referenced by multiple branches. `hardlink_bytes`
counts duplicate object bytes avoided by hard links on the current filesystem.

## CPU measurements

These are [local measurements](policy_cpu.json) from the benchmark script
`benchmarks/replay_policy.py` on PyTorch 2.14.1 CPU, one thread. The synthetic
workload uses two linear layers, Dropout, AdamW, recorded metrics and
`TrainingState`. Model setup and post-run verification are outside the timer.
Every mode verified all states and produced the same optimizer digest sequence.
The installed baseline was Replay 1.0.0.

| Model width and steps | Repeats | 1.0 median | 1.1 default | 1.1 adaptive | Adaptive, groups of 8 | 1.0 bytes | Adaptive bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128, 32 | 7 | 247.9 ms | 259.8 ms | 256.9 ms | 209.9 ms | 4,351,867 | 4,068,524 |
| 512, 16 | 5 | 783.4 ms | 643.9 ms | 602.0 ms | 588.7 ms | 30,953,065 | 30,857,933 |

Individual timings vary substantially. The smaller workload was slower
with either per-step 1.1 mode. Grouping changes durability. Compare the
settings on your own storage before choosing a commit policy.
