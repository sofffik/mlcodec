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
