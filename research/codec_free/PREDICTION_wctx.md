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

## Outcome (2026-12-02, free runner, 74,547,200 real weights of Qwen2.5-0.5B, 35 matrices; raw output in wctx_result.txt)
Base 10.6196 bits a weight; the shipped coder: default profile 10.6648, compact profile 10.6263 (= the base within 0.06 %).
1. HELD: column median -0.0015, row median +0.0097, both +0.0089 bit. No gain.
2. HELD: exponent given the previous in the row +0.0026, the one above +0.0014, both +0.0016.
3. FAILED twice, in the direction of "worse": the MED predictor costs 0.69 bit (I said 0.3-0.6), and sorting rows and
   columns by scale recovers nothing (0.70; I said "a little"). Sorted + neighbour classes -0.011.
4. HELD: top 3 mantissa bits given the exponent +0.0685 bit (0.65 % of the file); all 7 mantissa bits +0.0775 (0.73 %);
   sign 0.000. This is the only item of the list above the 0.05-bit bar, and nothing in the shipped coder uses it.
5. HELD: gate/up conditional +0.0002, mid/side -0.136; K/V conditional -0.009, mid/side -0.114; a partner's column
   medians -0.033 (own -0.067: the side information of 128-row matrices costs more than it saves).
Decision by the rule written above: the mantissa-given-exponent context is a candidate for the compact profile
(about 0.7 % on a single bf16 file, at the price of one more coded symbol per value); everything else is closed.
Not checked: whether this context is published elsewhere; other models; float32 files.
