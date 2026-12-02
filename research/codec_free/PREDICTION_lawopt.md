# Predict the K-type law, or store it? Size against rebuild speed on real files (written 2026-12-02 22:00, before the run)

Seen before writing this
- Real files, old code (run 46937553480): HauhauCS Q4_K_M against outside references: rebuild 11-21 MB/s, pack 7-9 MB/s.
  Sharp-Spark Q6_K_XL against an outside Q8_0 (run 46942864467): rebuild 207 MB/s - its law happened to be stored,
  not predicted ("law Q6_K 5.59 %" in its pack log).
- Laptop, fake files, new code: laws='fast' makes the container 5 points larger (8.1 -> 13.4 % for Q4_K, 5.9 -> 10.7 %
  for Q6_K) and the rebuild 1.8-2.6x faster (29 -> 76, 53 -> 95 MB/s). Fake laws are partly random, so the size cost
  on fake files is an upper bound: real laws compress better and are predicted better.

What is run (mode lawopt, three jobs, new code: integer-coded residuals, the search once a block):
both settings on (0) HauhauCS Q4_K_M + the QAT base K-type quant, (1) Sharp-Spark Q6_K_XL + an outside Q8_0,
(2) a whole repository with its own float file, 25 files (unsloth/Qwen3.5-0.8B-GGUF).

Predictions
1. Size cost of 'fast': HauhauCS 8.4 % -> 11-14 %; Sharp-Spark +0-1 point (its law was stored already);
   the whole repository +2-4 points of raw.
2. Rebuild speed, 'predict' -> 'fast': HauhauCS 11 -> 100-250 MB/s (the 4-core runner); the whole repository
   1.3-2.5x faster. Sharp-Spark unchanged (about 200 MB/s).
3. Pack speed: HauhauCS 9 -> 15-25 MB/s with 'predict' on the new code, 40-120 MB/s with 'fast'.
4. Every rebuild exact.

Decision: this is a default she chooses. What the run supplies is the price list: points of size against MB/s.
If 'fast' costs under 4 points and gives 5x or more on K-quant rebuilds, my recommendation will be 'fast' as the
default for serving (downloads are rebuilt far more often than packed) and 'predict' for cold storage.
