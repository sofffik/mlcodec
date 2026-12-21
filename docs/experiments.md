# Training and serving experiments

These experiments answer different questions. Compare each against its own baseline before combining them in a system. The results below come from project logs for [v0.2.12](https://github.com/sofffik/mlcodec/tree/v0.2.12/research).

## How much does it cost to record one AdamW step?

[Replay](../mlcodec/replay.py) recomputes an optimizer update from the preceding state and stores the gradient plus the corrections needed for exact recovery. Ten [captured GPU samples](https://github.com/sofffik/mlcodec/blob/v0.2.12/research/finish/results/replay_shipped_results.txt) used **1.08–1.16 bytes per parameter per step** versus 6.27–7.21 for a compressed difference. Each restored the sampled weights and both moment arrays bit for bit.

The [measurement script](https://github.com/sofffik/mlcodec/blob/v0.2.12/research/finish/replay_measure.py) describes the sampling intervals (every 16th or 64th value) and the unpublished input captures. The first full checkpoint and intervening steps still matter for recovery. Before using replay for fault tolerance, time the entire restart, check the resumed state and count every retained byte. See [standard checkpoints](model-storage.md) for a simpler starting point.

## Can several fine-tunes share GPU memory?

[VersionStore](../mlcodec/versions.py) keeps a common base in memory and applies a packed difference in place. The accelerated path uses Triton. A switch between two fine-tunes goes through the base.

- On an [NVIDIA L4](https://github.com/sofffik/mlcodec/blob/v0.2.12/research/ckpt-pub/colab/kernel_results.txt), switching from the SmolLM2-360M base to one of three variants took 7.9–9.6 ms. Uploading a full copy from pinned RAM took 58.6–58.7 ms. The differences occupied 12.6%, 26.0% and 58.4% of one full copy.
- Across [19 variants](https://github.com/sofffik/mlcodec/blob/v0.2.12/research/finish/results/versions_sizes.txt) the median was 47% of a full copy. Four needed a full copy.
- In a separate [NVIDIA T4 serving test](https://github.com/sofffik/mlcodec/blob/v0.2.12/research/ckpt-pub/fork/t4job/out_whole/out__versions_results.txt), 40 requests of 16 output tokens each across Qwen2.5-1.5B and two variants produced 20.4 tokens/s versus 17.5 with full reloads. Outputs matched.

Track switch latency, total memory and request throughput separately. Compare with the model mix and batching policy of the application.

## What does lossless KV-cache storage save?

The [8,192-token Qwen2.5-0.5B-Instruct run](https://github.com/sofffik/mlcodec/blob/v0.2.12/research/ckpt-pub/results/r61b_result-ubuntu-latest.txt) stored a BF16 cache at 67.08% of its original bytes in compact mode. FP16 retained 85.67%. The test measured compression of stored arrays. Token count stayed constant.

A context-reduction experiment should also measure input tokens, task scores, time to first token, restore latency and peak GPU memory against the full-context run. [Follow-up hypotheses](https://github.com/sofffik/mlcodec/blob/v0.2.12/research/kv_tokens_2026-12-01.md) include sharing a prefix across related models.

## Related work

[DSC Core](DSC.md) studies reuse of structure during training and computation. Its individual experiments have separate evaluation criteria. See the [benchmark index](../benchmarks/README.md) and [licensing terms](../COMMERCIAL.md).
