# A cheap prediction of the K-type law, against the full scale search (written 2026-12-02 22:10, before the probe)

Why: the rebuild of a K-type quant runs the quantiser's scale search again (about 150 CPU cycles a weight; 11-21 MB/s
on real files). laws='fast' removes it but stores the law as it is. A middle way: predict the law from quantities
that cost one pass - the search's own STARTING point (sub-block minimum and maximum, scale = (max - min) / levels),
quantised against the file's own d and dmin.

Probe: real tensors (bartowski Qwen2.5-0.5B-Instruct: float file and Q4_K_M / Q5_K_M / Q6_K files), fetched by range
requests, 16 384 blocks a tensor. Cost of the law's body = sum of order-0 entropies of the residual columns.

Predictions (Q4_K, bits per block of 256 weights; raw 96)
- stored as it is: 75-90; after the cheap prediction: 40-55; after the full search: 15-30.
- so the cheap prediction recovers 50-70 % of what the search recovers, and costs 1-1.5 points of file size more
  than the search (and 2-3 points less than storing).
- Q6_K (scale only): the cheap prediction is closer to the search than for Q4_K (no min to get wrong).
Probability that cheap is within 1 point of file size of the search: 40 %.

Decision: within 1.5 points -> build laws='cheap' and propose it as the default (speed of 'fast', nearly the size of
'predict'). More than 3 points -> not worth a third mode.

## OUTCOME of the probe (2026-12-02 22:20, laptop, 16 384 blocks a tensor, three tensors a type; bartowski files, which are imatrix quants)
Body of the law as % of the file:

| type | stored as it is | cheap prediction | full search | cheap minus search |
|---|---|---|---|---|
| Q4_K | 7.22-7.33 | 3.47-3.54 | 2.89-3.10 | +0.44 to +0.58 |
| Q5_K | 5.89-5.99 | 1.87-1.91 | 1.70-1.78 | +0.13 to +0.17 |
| Q6_K | 6.94-7.04 | 2.63-2.75 | 2.17-2.43 | +0.32 to +0.46 |

The cheap prediction recovers 87-96 % of what the full search recovers (predicted: 50-70 %): better than predicted.
It is within 0.6 point of file size of the search on all three types (I gave that 40 %).
Why I was too pessimistic: on these files the full search itself is exact on only 54-67 % of the fields - the files
were quantised with an importance matrix our search does not have - so the search has less of a lead to lose.
On quants made WITHOUT an importance matrix the search is close to exact and its lead over the cheap prediction is
larger: not measured here.
Built: laws='fast' now means this cheap prediction (segment flag lawp = 2). Real whole files: run lawopt.
