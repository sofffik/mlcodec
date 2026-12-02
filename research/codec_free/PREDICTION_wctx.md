# Direction 4 of Sofi's idea map on REAL weights: contexts and predictors for bf16 weights (written 2026-12-02, before the run)

Her list (map pasted 2026-12-02, direction 4): column scale calibration by the median exponent; cross-tensor lifting of
paired matrices (gate/up, Q/K); top mantissa bits coded given the exponent; a first-order chain on exponents; 2-D
predictors (Paeth / MED) after sorting rows and columns by scale.

What exists already
- her own `bf16_diagnostic.py` on real Qwen2.5-0.5B, run on our server 2026-12-02 (10 gate/up pairs): base 10.54-10.59
  bits a weight; column calibration (her P2) -0.06..+0.018 bit; gate -> up difference (her P1) -0.61..-0.66 bit, the same as
  against a shuffled partner; conditional coding -0.003..-0.005 bit.
- ours, earlier, other models: exponent given neighbours (left / above / row + column class) 0.02-0.26 POINTS of file size.
- never measured by anyone here: top mantissa bits given the exponent; 2-D predictors after sorting; K/V and shared-input pairs.

This run: Qwen/Qwen2.5-0.5B (bf16), layers 0 / 6 / 12 / 18 / 23, the seven 2-D matrices of each. Ideal code lengths with the
table cost counted (12 bits per used table cell, side information counted), bits per weight, against the base
"exponent by its own frequency + sign and 7 mantissa bits raw"; the shipped coder's real size is printed next to it.
In this model Q is 896x896 but K and V are 128x896 (grouped attention), so the "Q/K" pair of the map cannot be paired
element by element; K/V can, and Q/K/V share their input columns - both are measured.

Predictions (gain in bits per weight; 0.05 bit = 0.5 % of the file)
1. column calibration: -0.06..+0.02; row: the same; both: the same. No gain.
2. exponent given the previous exponent (along the row, along the column, both): 0.00-0.03.
3. MED predictor on exponents: 0.3-0.6 bit WORSE unsorted (a difference of independent values has more entropy); sorting
   rows and columns by mean exponent recovers a little, still below the base.
4. top 3 mantissa bits given the exponent: +0.03..+0.08; all 7 mantissa bits given the exponent: +0.03..+0.10. The only
   item I expect above noise: inside the top binades the density falls, so the leading mantissa bits are not uniform
   (for a normal law about 0.07 bit; real weights have heavier tails, so less).
   Sign given the exponent: 0.000.
5. pairs: gate/up and K/V conditional 0.00 +-0.01, mid/side -0.3 per weight; a partner's column medians instead of the
   tensor's own: equal to item 1 within 0.01.

Decision: an item at or above 0.05 bit a weight on the whole sample goes into the coder as a candidate (the mantissa
context is one more context in the compact mode). Below that it is closed with its number.
