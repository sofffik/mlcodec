# Predictions, written before the runs (2026-12-22)

Card for the main run: L4 (24 GB). Weights BF16. "Copy" = one full set of weights.
PCIe from pinned memory is about 12.3 GB/s on both T4 and L4 (earlier logs), so a copy of
SmolLM2-360M (0.72 GB) costs about 59 ms and a copy of Qwen2.5-1.5B (3.09 GB) about 250 ms.

| # | Question | Prediction | What it decides |
|---|---|---|---|
| 1 | Versions A to B, both deltas on the card, 360M | 10-20 ms median (two deltas are decoded, the old logs measured base to A only: 7.9-9.6 ms) | if above 30 ms the "7x faster" claim is dropped |
| 2 | Packed delta kept in pinned host RAM, decoded on the card | light: 15-25 ms, heavy: 45-60 ms; 2-3x faster than a full upload for light ones, no gain for heavy ones | if 2x or better for light ones, this becomes the recommended mode |
| 3 | Library option `cache_bytes` (unpinned host memory) | 1.5-3x slower than #2 | if so, pin the host streams in the library |
| 4 | Second buffer, next version uploaded ahead of time | under 1 ms per switch whenever generation takes longer than the upload; +1 copy of VRAM | the strongest baseline: where it applies, Versions wins on VRAM only |
| 5 | Uncompressed XOR delta on the card | 6-12 ms, 100 % of a copy per version | same VRAM as resident copies, so never useful |
| 6 | Sparse XOR (index + value) | light: about 70 % of a copy, heavy: over 200 % | loses on memory |
| 7 | nvCOMP on the split bytes of the difference | ANS smaller than the ladder (light: 8-10 % against 12.6 %), 3-6x slower to switch; Bitcomp larger, similar speed | if ANS is smaller AND within 2x in time, the ladder has no reason to exist |
| 8 | Unrelated model (Coder against the base) | 100 % of a copy, no memory gain | must be named as the bad case |
| 9 | Tokens/s, 64 new tokens per batch, switch before every batch | all methods within 5 % of resident copies for 360M; upload 10-15 % behind for 1.5B | the throughput claim holds for short answers only |
| 10 | Tokens/s, 1 new token per batch, switch before every batch | Versions 1.5-2.5x the pinned upload; prefetch in between | the case where Versions wins on speed |
| 11 | Bits after 1000 random switches | equal to the reference in every version; generated tokens equal to resident copies | any difference stops the work |
| 12 | LoRA adapters | under 5 % of a copy each, switch under 5 ms, 10-30 % slower tokens in PEFT unless merged | for LoRA fine-tunes, serve LoRA, do not use Versions |

Added before the first GPU run on a real card, after the prior-art search found cmx (Scale AI, December 2026):

| # | Question | Prediction | What it decides |
|---|---|---|---|
| 13 | cmx archives given the base, on the same card | 20-30 % smaller than the ladder, decode 10-25 ms for 360M (similar to Versions), but one more full copy of VRAM because the base has to stay intact | if cmx is also faster, Versions keeps only the "no second copy" advantage: better below about 4 copies' worth of packed deltas, worse above |
| 14 | cmx archives in pinned host RAM | light: 12-25 ms, heavy: 35-50 ms, beats packed Versions in host RAM on heavy fine-tunes | same |
