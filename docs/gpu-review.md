# What is measured on a GPU and what is not

Reviewed on 2026-12-22 for version 0.5.0. The new comparison lives in [benchmarks/gpu](../benchmarks/gpu).
Its [predictions](../benchmarks/gpu/PREDICTIONS.md) were written before the runs.

| Claim | Evidence | Verdict |
|---|---|---|
| Three light fine-tunes and the base of SmolLM2-360M take 1.16 GB instead of 2.88 GB | T4 log, BF16: 89 + 157 + 198 MB beside 0.72 GB | Holds for BF16 weights only, scratch memory excluded. The same checkpoints served in FP16 need 237 and 332 MB for the first two, 2.1-2.7 times as much. |
| A switch takes 7.9-9.6 ms against 58.7 ms for a full copy (L4) | L4 log of a separate kernel script, base to version | Holds for one difference. A to B decodes two. The packaged library was not timed on an L4. |
| The same on a T4 | Two runs of `compare.py` on 2026-12-21, FP16, [raw files](../benchmarks/gpu/results) | A to B 12.4-13.7 ms, prepared pair 7.4 ms, pinned upload 59 ms, all bit-exact. These runs were not in the repository until now. |
| Faster first token | Same T4 runs, eager mode | Not proven. Two copies already on the card, which need no work to switch, took 45.8 ms while the pair took 35.0 ms, so the noise is larger than the effect. With a captured CUDA graph the order is as expected: resident 8.8, pair 16.8, A to B 22.3, upload 67.8 ms. |
| Generation throughput up 17 % on a T4 | The summary on `dev` says 1.07-1.25x. No raw log of this run was found on `dev`. | Unconfirmed until repeated. |
| 7B models | L4 log | With the older PyTorch decoder a switch to Qwen2.5-7B-Instruct took 2765 ms, twice as long as a pinned upload (1348 ms), and 3.2 GB of scratch. The Triton path was never timed on 7B. |
| Overlapped layer streaming starts computing sooner | T4 runs, synthetic network | Does not help: 2.77 and 3.51 ms against 2.69 and 2.63 ms for the plain whole-model switch. |
| vLLM adapter | Tests against a stand-in for the engine | Never run in a real vLLM engine. |
| Bit-exact | Every GPU log, and 105 tests on an RTX 4050 | Holds in everything measured so far. The built-in `verify` compares two sums, not all bits. The benchmarks compare all bits. |

## Found while reading the code

- **The first switch between each new pair of code widths compiles a kernel.** On the laptop card this took up to
  about 0.45 s against 1-3 ms afterwards. Switch once between all pairs before serving.
- **`cache_bytes` uploads from ordinary memory**, not pinned memory, so a cache miss is slower than it has to be.
- The strongest alternative was missing from the older comparisons: a second buffer, filled with the next version
  while the current one is computing.
