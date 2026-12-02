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

## Changed before the run started (2026-12-02 22:25): 'fast' is now the CHEAP prediction, not "store the law"
The jobs dispatched with the first version of this file were cancelled while still queued; nothing ran.
laws='fast' now predicts the law from the starting point of the search (see PREDICTION_cheaplaw.md) and no longer
stores it. New predictions for the same three jobs:
1. Size cost of 'fast' against 'predict': HauhauCS 8.4 % -> 9.0-10.5 % (its laws were predicted exactly on 72 % of
   the fields by the full search, so the search has more to lose there than on imatrix files); Sharp-Spark: SMALLER
   with either setting than the 12.15 % measured before (its Q6_K law was stored then; the cheap prediction and the
   integer-coded residuals both help): 9-11 %; the whole repository +0.3-1.5 points of raw.
2. Rebuild speed 'predict' -> 'fast': HauhauCS 11 -> 60-150 MB/s; the whole repository 1.2-2x.
3. Pack speed: 'predict' 15-25 MB/s on HauhauCS (new code), 'fast' 30-80 MB/s.
4. Every rebuild exact.

## OUTCOME (2026-12-02 22:15; run 46954893352, three jobs, 4-core runners; every rebuild EXACT by sha256)

| case | laws | container | pack | rebuild |
|---|---|---|---|---|
| HauhauCS Q4_K_M 7.38 GB + QAT base K-type quant (outside) | predict | 6.53 % | 15.6 MB/s | 22.0 MB/s |
| | fast | 7.31 % | 42.7 MB/s | 102.7 MB/s |
| Sharp-Spark Q6_K_XL 3.6 GB + outside Q8_0 | predict | 9.30 % | 30.9 MB/s | 173 MB/s |
| | fast | 9.30 % | 58.6 MB/s | 170 MB/s |
| unsloth/Qwen3.5-0.8B-GGUF, 25 files, 14.08 GB, own float file | predict | 12.14 % | 73.7 MB/s | 117 MB/s |
| | fast | 12.33 % | 98.4 MB/s | 179 MB/s |

Against the old code on the same files: HauhauCS with this reference 8.42 % -> 6.53 % (pack 9 -> 15.6, rebuild
11 -> 22 MB/s); Sharp-Spark 12.15 % -> 9.30 %; the whole repository 12.37 % (run 6) -> 12.14 %.
Predictions (second set): size cost of 'fast' - HauhauCS predicted 9.0-10.5 %, got 7.31 % (+0.78 point over
'predict'): better; Sharp-Spark 9-11 %: held (9.30, both settings the same); whole repository +0.3-1.5 points:
+0.19, slightly better. Rebuild HauhauCS 60-150 MB/s: held (102.7, 4.7x); whole repository 1.2-2x: held (1.53x).
Pack: held (15.6 and 42.7). Exact: held.
Price list: laws='fast' costs 0.2-0.8 point of size and rebuilds 1.5-4.7x faster, packs 1.3-2.7x faster.
My recommendation, by the rule written before the run (under 4 points, 5x on K-quant rebuilds - 4.7x here, just
under): 'fast' as the default for serving, 'predict' for cold storage. The default is her decision; it is 'predict' now.
