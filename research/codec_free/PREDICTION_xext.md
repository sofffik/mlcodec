# References from another repository, built: real files (written 2026-12-02 evening, before the run)

What is new since PREDICTION_xref.md: the feature exists (container version 6). The reference file is NAMED in the
container (size + sha256) and not stored; the reader supplies it. The earlier run measured a pair packed together and
subtracted; this run measures the real container of the target alone and rebuilds the target from container + reference.

Target: HauhauCS Gemma4-12B-QAT-Uncensored Q4_K_M, 7.38 GB, 96.82 % alone. Five references, one job each (mode xext).

Predictions, container size as % of the target (pair measurement in brackets):
- sibling uncensored fine-tune, float (7.13): 7.0-7.3. Same coding path as in the pair.
- QAT base, K-type quant (18.45): 18-25. In the pair the seat was chosen by type, so the direction may have been the
  other way round (the reference predicted from the target); now the direction is fixed. Not the same number.
- QAT base, Google's Q4_0 (21.47): 21-28, same remark.
- plain base, float (72.26): 72-73.
- plain base, Q4_K_M (74.06): 74-80.
Rebuild: sha256 equal in all five (95 % - it is the same code that passes the fake-file tests, on a 24 GB reference for
the first time; memory is the risk). The reference file unchanged; the output folder holds only the target.
Speed (never forget it): pack 15-40 MB/s of the target, rebuild 30-60 MB/s. Float references are the slow ones
(a 24 GB file read through a 16 GB machine).
Nearest-relative score (share of codes predicted exactly on a sample of 8 tensors): its ranking of the five references
equals the ranking by measured size - all 10 pairs in order: 75 %. Expected scores: sibling > 0.9, QAT quants 0.6-0.85,
plain base 0.15-0.35.

Decision: all five exact and the sizes as predicted -> the feature is pushed, and the 7 % of Hub bytes without a float
file is re-measured with a picker over the files of the base_model tree. A rebuild that differs -> the feature is not
pushed until the cause is found.

## OUTCOME (2026-12-02 21:40; run 46937553480, five jobs, all finished; `xext_results/`)
Target alone 96.82 %. Container with the reference NAMED and not stored, % of the target; rebuild from container + reference:

| reference | score | container | predicted | pair measurement | rebuild |
|---|---|---|---|---|---|
| sibling fine-tune of the QAT base, float | 1.0000 | 7.16 % | 7.0-7.3 | 7.13 | exact |
| QAT base, K-type quant | 0.9921 | 8.42 % | 18-25 | 18.45 | exact |
| QAT base, Google's Q4_0 | 0.7539 | 19.14 % | 21-28 | 21.47 | exact |
| plain base, float | 0.1294 | 72.29 % | 72-73 | 72.26 | exact |
| plain base, Q4_K_M | 0.1413 | 74.24 % | 74-80 | 74.06 | exact |

- Sizes: three of five inside the predicted range. The two quantised QAT references came out BETTER than predicted
  (8.42 and 19.14). Cause, as the prediction itself suspected: in the pair measurement the seat was picked by type,
  so the reference was predicted from the target; with the direction fixed a K-type quant of the true base is almost
  as good a reference as the float file (8.4 % against 7.2 %).
- Rebuild: sha256 equal in all five; the reference untouched; without the reference the unpack is refused. Held.
- Score against size: 9 of the 10 pairs in order (Kendall 0.8). The one inversion is between the two useless
  references (0.1413 / 74.24 % and 0.1294 / 72.29 %). The prediction "all 10 in order" FAILED by that pair; the
  picker's choice is unaffected.
- Speed FAILED: pack 7-9 MB/s of the target (predicted 15-40), rebuild 11-21 MB/s (predicted 30-60).
  Cause, measured afterwards on the laptop (`research/packprof/`): the K-quant law is predicted by re-running the
  quantiser's scale search, in pack AND in unpack, and it ran twice a block; with zstd -9 on the residuals and ten
  numpy passes on top. I predicted the speed without having profiled this path. Since then: residuals through the
  integer coder, the fold in C, the search once a block - pack on the laptop 12 -> 21 MB/s (Q4_K), 21 -> 38-41
  (Q6_K). The search itself remains: about 150 CPU cycles a weight.
Decision taken: the feature is pushed. The slow rebuild of K-quants is now the main speed debt of the repo mode.
