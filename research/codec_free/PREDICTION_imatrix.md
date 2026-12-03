# Can the quantiser's importance weights be recovered from the quantised tensor itself? (written 2026-12-03 02:24, before the probe)

Whose idea: mine, from tonight's numbers. Not searched in the literature yet.
Why: 70.7 % of the surveyed Hub GGUF bytes are importance-matrix quants (48.3 % in repositories that ship the matrix
file, 22.4 % that do not). ggml's quantiser weighs weight j of a row by qw[column of j] * sqrt(sigma2 + x_j^2): the
importance is ONE number per input column, the same for every row of the tensor. Our prediction uses no weights, and
that is where the misses are: the parity flip (the quantiser flips the weight of least weighted x^2), the choice of
the codebook row (weighted distance), the scale search of the K-types (round 63b: with the uploader's matrix and
release 99.05-99.79 % of blocks come out identical).
A vector of one number per column (896-4096 numbers a tensor) costs nothing to store. If it can be FITTED from the
quantised tensor and the reference, every importance-matrix quant gets a better prediction without the matrix file.

Probe (numpy, laptop, real fixture: unsloth/Qwen3.5-0.8B-GGUF UD-IQ2_XXS against its BF16, 2048 rows of 1024 columns
of four attention tensors): fit log qw per column on the parity flips of the first half of the rows (which of the 8
weights was flipped, a soft-min choice model), test on the second half.
Predictions
1. Held-out groups with an odd number of negatives: the flipped weight is guessed right for 91-94 % without weights
   and 97-99 % with the fitted weights.
2. With the same fitted weights in the row choice (weighted squared distance): stored row = nearest for 86-91 % of
   the groups instead of 82 %.
3. The fitted weights of the four tensors of one layer type are NOT alike (each tensor has its own input statistics):
   rank correlation between tensors under 0.5.
Decision: 1 and 2 hold -> worth building (sign codes and rank codes of the codebook types first, then the K-type
scale search, which is the larger prize). If the fit does not transfer to the held-out half, the weights are not
per column in this file or the model of the flip is wrong, and I look at the residual choices before going on.

## OUTCOME of the probe (2026-12-03 02:26, laptop; unsloth/Qwen3.5-0.8B-GGUF UD-IQ2_XXS against BF16; four attention tensors, 2048 rows x 1024 columns each; fit on rows 0-1023, test on rows 1024-2047; `imx_probe.py`)
1. the flipped weight guessed on held-out odd groups: 92.2-93.7 % without weights -> 97.8-98.0 % with the fitted
   per-column weights (train 98.5 %). YES (predicted 91-94 -> 97-99). Whole sign patterns exact, held-out half:
   96.1-96.9 -> 98.9-99.0 %.
2. stored row = nearest row, 20 000 held-out groups: 80.7-82.0 % plain; 83.1-84.2 % with the quantiser's known factor
   sqrt(sigma2 + x^2) and no column weights; 83.8-84.5 % with the fitted weights. NO (predicted 86-91 %). The column
   weights add 0.3-0.7 point; the row misses come from something else (the quantiser picks the row at its search scale
   and from a neighbour list, then re-rounds the scale) - not examined.
3. rank correlation of the fitted weights between tensors: layer 0 against layers 1, 2, 4: -0.05; among layers
   1, 2, 4: 0.72-0.81. My "under 0.5" was wrong for three of the six pairs.
What it means
- The importance weights ARE per column and can be fitted from the file: the sign codes of the codebook types would
  fall to roughly a third (patterns missed 3.1-3.9 % -> 1.0-1.1 %). Sign codes are 3.0 % of an IQ2_XXS tensor against a
  float (5.8 % on the mradermacher fixture), so the gain is 2-4 points of 15-19 %.
- A limit I did not see before the probe: the flips identify the weights only WITHIN each group of 8 columns (the
  choice is an argmin inside the group); the level of one group against another is free. The K-type scale search
  needs ratios across 16-32 columns, so it needs the matrix file itself (shipped by repositories holding 48.3 % of
  the surveyed bytes) or another signal.
- By the rule written above (1 AND 2), not built now. Sized against the other open item: the 1-bit types remove about
  1.05 % of the Hub's GGUF bytes, the sign gain about 0.25 %.
Not tested: the K-type search with the shipped matrix file (the larger prize; round 63b gives its bound: 99.05-99.79 %
of blocks identical with the uploader's release and matrix); other publishers' files; whether the fit survives a
quantised reference.

(Clock times of the sections written after 01:45 on 2026-12-03 were first put in by guess and ran hours ahead; corrected at 02:35 from the run and commit times. The order - prediction, then run - is as written.)
