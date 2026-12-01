# Replay log vs in-memory checkpoints at scale: my prediction, written 2026-11-29 09:10 BEFORE measuring or reading the papers

Setup assumed: ZeRO/FSDP-sharded AdamW, fp32 master + m + v = 12 B/param (16 B with a bf16 copy), each rank snapshots its
own shard. Our per-step log = the step's bf16 gradient, coded (~1.0-1.1 B/param measured on Pythia-160m), plus a
near-empty correction; a full checkpoint every N steps as the base.

1. Lost work per failure: about the same for both. Gemini-style in-memory checkpointing already claims one checkpoint per
   iteration, so it loses <= 1 step, like ours. In both cases the cost of a failure is dominated by detection +
   restart + reloading (minutes), not by the steps lost.
2. Network bytes per step: ours ~12x less (1.05 vs 12-16 B/param). That matters only if the in-memory checkpoint traffic
   does not fit into the idle gaps of training traffic. Gemini claims it does on its clusters, so in $ the gain is
   ~0 there; it is real where the network is busy (big MoE all-to-all, cross-region) or for remote/disk persistence.
3. Host RAM: ours needs one full shard + N step logs (~(12 + N x 1.05) B/param per replica) vs Gemini's 1-2 full
   replicas of 12-16 B/param. Roughly equal at N ~ 10; worse beyond; i.e. no RAM gain unless N is small.
4. Restore time: + N replays on CPU. Throughput ~250-300 M params/s per thread (0.6 s per 162M on x86). For a 70B model
   on 1k ranks (70M params per rank) one step is ~0.25 s per thread; N = 100 steps ~25 s per thread, ~3-5 s with 8
   threads: small against minutes of restart.
5. Writer-side cost: the writer must replay EVERY step on the host to keep the shadow state (or copy the full state over
   PCIe to compute the correction). For 70M params per rank that is ~0.25 s of one CPU core per step, fine for a multi-
   second step; for small shards trivial.
6. $: lost work is equal, so the $ difference comes only from network/RAM, likely < 1% of the run cost on a well-built
   cluster. Verdict I expect: a company would NOT pay for it as a replacement for in-memory checkpointing; possibly as
   a cheaper way to PERSIST every step off the cluster (disk / object store / another region), or for audit
   (bit-exact replay of training history), where 12x fewer bytes is the product.
