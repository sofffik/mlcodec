# Which part of T12m8 costs the ~750 steps? Predictions written 2026-11-27 ~03:45, BEFORE any of these runs

Setup: Pythia-1b architecture from scratch, WikiText-103, 4000 steps x 8 x 512, lr 3e-4 constant after 200 warm-up, seed 11.
Measured so far (seed 11): exact 4.837 at step 4000; T12m8 4.946 (gap +0.109; +0.037 at 2000).
Noise floor: the same T12m8 config run twice gave 5.172 vs 5.160 at step 2000 (0.012), so single-seed gaps under ~0.02 are not readable.

T12m8 is three changes at once: W = weights 12 bit per row, RANDOM rounding; M = m to 8 mantissa bits, random; V = v as row x column (Adafactor-style).

Correction to the incoming hypothesis ("updates under half a cell are rounded to zero, worse as lr decays"):
- the weight rounding is already random (unbiased), so small updates are not systematically lost, only made noisy;
- lr does not decay in these runs; so a growing gap cannot come from decay.
Arithmetic for W: 2-D weights at init std ~0.0125-0.02, row max ~0.06 -> cell 2^-15 = 3e-5; Adam update ~lr = 3e-4 = ~10 cells -> rounding noise small.
1-D tensors (LayerNorm gains ~1, biases) are ONE row each: cell ~2^-10 = 1e-3 > update 3e-4 -> most steps are 0-or-1-cell jumps: unbiased, but noisy. Few weights, but they matter.

Predicted gap at step 4000 vs exact (seed 11):
- VF (v row x column only):  +0.07 .. +0.11   <- main suspect; would mean v is what the state must keep per weight
- W12 (weights 12 bit only): +0.00 .. +0.03   (1-D tensors; the logged stats should show 'vec' median update << 1 cell, 'mat' >> 1 cell)
- M8 (m 8 bit only):         +0.00 .. +0.01   (relative error 2^-8, unbiased: indistinguishable from noise)
The three should roughly add up to +0.11.

What changes after the result:
- VF carries it -> the next tests are on v, not on weights: T12m8rc (v row x column x 3-bit correction, already coded, ~31 bits),
  and v in 8 bits per weight; the Kahan / bf16-weight variants are not needed.
- W12 carries it -> the incoming plan (b) 12 bit + k-bit remainder (Kahan), (c) bf16 round-to-nearest; plus 'W12 with 1-D tensors kept fp32'.
- M8 carries it -> m needs more bits; cheap to test 12 bits.

## Result 1 (04:48): VF alone +0.128 at step 4000 (T12m8 +0.109; seed-to-seed exact 0.006) -> v row x column carries the whole gap.
My range was +0.07..+0.11: the direction held, the size was a bit above the range.

## Predictions for the v arms, written 04:58 BEFORE running (seed 11, gap at step 4000 vs exact 4.837)
- VR  (v = row x column x 3-bit per-weight correction, sums repaired; ~3 bits/weight for v): +0.02 .. +0.06
- VE8 (v = its exponent only, 8 bits/weight, random rounding inside the binade):           +0.00 .. +0.03
Decision: the cheaper one that stays within ~0.02 goes into the full combination (W12 + M8 + that v), then a second seed.

## Prior art for v (to name in the report)
- Adafactor (Shazeer & Stern 2018): v as row mean x column mean / total mean = our VF.
- 8-bit optimizers (Dettmers et al. 2021): block-wise quantised m and v, dynamic (log-like) code.
- Li, Chen, Zhu 2023, "Memory Efficient Optimizers with 4-bit States" (NeurIPS): rank-1 normalisation of v (scale per
  element = min(row max, column max)), then 4-bit linear quantisation without zero. Closest known method to VR.
  How VR differs, as coded in rc_: (1) the base is the Adafactor product of MEANS, not the min of row/column MAXIMA;
  (2) the per-weight part is 3 bits in the LOG domain (x1/16 ... x8, powers of two, round to nearest), not 4 linear levels
  of the normalised value; (3) after the correction the row and column SUMS are rescaled back to the true sums.
  Whether these differences matter is not known until VR runs; a 4-bit Li-style arm would be the fair comparison.
- ECO (Nikdan et al. 2026): weight rounding error folded into m (weights side; not needed while weights cost ~0).

## Result 2 (07:21, VE8 still running): VE8 FAILED my prediction badly: +0.156 at step 3500 (predicted +0.00..+0.03), worse than VF.
VR (row x column x 3-bit correction): +0.068 at 4000 (predicted +0.02..+0.06): halves VF, does not close it.
W12 -0.004, M8 +0.005 at 4000: both as predicted (noise).
Post-mortem, measured in sim/ema_round.py (scalar EMA, b2 = 0.95, g ~ N(0,1), 600 steps, re-rounded every step):
- exponent only, random rounding: stored/true v 5-95% [0.32, 2.14]; Adam step 13% too large on average, +-33% noise.
  The per-step change of v (5%) is far below the cell (x2), and the rounding noise piles up ~1/(1-b2^2) = 10x in variance.
- round to nearest is NOT the fix I expected: v gets STUCK (decreases below half a cell never happen): median x1.29 (0 bits),
  x3.4 (2 bits), x1.39 (3 bits). So stagnation is real, but for v, not for the weights.
- 4 mantissa bits: random [0.90, 1.11], step noise 3%; nearest [0.92, 1.07]. 6 bits: ~1-2%.

## Predictions for the next arms, written 07:30 BEFORE running (seed 11, gap at 4000 vs exact 4.837)
- VE12 (v = 8-bit exponent + 4 mantissa bits, random rounding; 12 bits/weight):  +0.00 .. +0.02
- VE11 (3 mantissa bits; 11 bits/weight):                                        +0.01 .. +0.04
- T12m8e12 (weights 12 + m 17 (sign, 8 exp, 8 mant) + v 12 = 41 bits = 5.1 B/weight, vs 12 B exact): +0.00 .. +0.02

## Known baseline added (request from the main session): bitsandbytes 8-bit Adam (Dettmers et al. 2021), written 07:50 BEFORE running
bnb 0.50.2 on this machine stores m and v as uint8 with one float32 absmax per 256 values (not 2048): 1.016 B per state.
Bytes per weight (state only): exact 12 | T12m8e12 5.1 (1.5 + 2.1 + 1.5) | D8b16 / D8b16s 4.03 (2 + 1.016 + 1.016) | D8w12 3.53 (1.5 + 2.03)
Predictions, seed 11, gap at 4000 vs exact:
- D8b16  (bnb 8-bit m, v + weights rounded to bf16 by NEAREST each step): +0.05 .. +0.15. The bf16 cell of a typical weight
  (|w| ~0.015) is ~6e-5, about twice our 12-bit row cell, so the median update is ~0.3 cell and nearest rounding drops most
  of them (weight stagnation, the Zamirai et al. 2020 effect).
- D8b16s (the same, bf16 by RANDOM rounding): +0.01 .. +0.05 (only bnb's 8-bit v left; its dynamic code is coarse in places)
- D8w12  (bnb 8-bit m, v + our 12-bit weights):  +0.01 .. +0.05

## Result 3 (10:05): T12m8e12 (5.1 B) -0.010 = matches exact (predicted +0.00..+0.02: held). VE12 +0.005 (held).
D8b16 (bnb 8-bit + bf16 nearest, 4.03 B) +0.058 (predicted +0.05..+0.15: low end); flat to step 3000, then jumps.

## Byte budget arm (main session's proposal), written 10:20 BEFORE running
T12b8e12 = 12-bit weights + m in bnb's block-wise dynamic 8 bit (bnb's own quantize_blockwise, absmax per 256, nearest)
+ v 8-bit exponent + 4 mantissa bits (random): 1.5 + 1.016 + 1.5 = 4.02 B/weight, equal to D8b16 (4.03 B).
bnb quantize/dequantize checked on the machine: uint8, absmax per 256 values, relative error median 1.3%, 90th pct 4%.
Predictions, seed 11, gap at step 4000 vs exact:
- D8w12   (bnb m AND v 8 bit + our 12-bit weights, 3.53 B): +0.01 .. +0.06. bnb's v code loses precision for small
  values inside a block (v spans decades), and v moves only 5% per step -> my scalar sim says it gets stuck below ~4 bits.
- T12b8e12 (bnb m only + our v 12 + w 12, 4.02 B):          +0.00 .. +0.03. m (b1 0.9) moves ~10% per step, above
  bnb's ~1-4% error, so nearest rounding should not stick.
Reading: D8w12 minus T12b8e12 = what bnb's 8-bit v costs over our 12-bit v; T12b8e12 = what bnb's m costs.

## Result 4 (10:49): D8w12 (bnb 8-bit m and v + our 12-bit weights, 3.53 B) = -0.013: matches exact.
My prediction +0.01..+0.06 FAILED (in the good direction). Post-mortem, measured with bnb's own block quantizer on the
machine (sim_bnb_v.py: EMA b2 0.95, v spread e^(2*N(0,1)) across values, 600 steps, re-quantised every step, nearest):
stored/true v 5-95% [0.81, 1.17], median 0.992, step noise 6% (upper-half values [0.89, 1.10]). bnb's code is NOT
"exponent only": each block is normalised by its max and values near the max keep ~1% resolution, so the 5% moves are
above half a cell and v does not stick. My mistake was to treat "8 bits" as factor-2 cells.
So all of D8b16's +0.058 comes from bf16 weights by NEAREST rounding (weight stagnation, Zamirai et al. 2020).

## Next arms, written 11:05 BEFORE running (gap at step 4000 vs exact of the same seed)
- D8w12 seed 12 and D8b16 seed 12: the same as seed 11 within ~0.015 (seed-to-seed spread of exact: 0.006).
- D8w10 (10-bit weights, 3.28 B): +0.00 .. +0.03. Cell 4x coarser: matrix update median ~0.16 cell; random rounding keeps the mean,
  noise per step 4x larger.
- D8w8  (8-bit weights, 3.03 B):  +0.02 .. +0.10.
- D8b16s (bf16 by random rounding, 4.03 B): +0.00 .. +0.02 (the known fix for bf16 stagnation).

## Learning-rate decay test (Sofi approved, via the main session), written 2026-11-29 08:40 BEFORE running
Every run so far used CONSTANT lr 3e-4 after warm-up. Now SCHED=cos: cosine from 3e-4 (step 200) to 3e-5 (step 4000), seed 11.
Arithmetic for the end of the decay (lr 10x smaller): matrix update / 12-bit cell drops from ~0.66 to ~0.07; for 10 bits ~0.016;
for bf16 (cell 2^-8 of |w|, about 2x the 12-bit row cell for a typical weight) ~0.03. Random rounding keeps the mean, but the
rounding noise is ~sqrt(p) cell per step vs an update of p cells, so noise/update grows ~3x (12 bit) to ~8x (10 bit) late,
and the weights keep a noise floor that the lr decay cannot remove. Nearest rounding drops almost all late updates.
Predictions, gap at step 4000 vs exact@cos of seed 11:
- exact@cos itself: lower loss than constant exact (4.837): about 4.70 .. 4.78
- D8w12@cos  (3.53 B): +0.00 .. +0.02
- D8w10@cos  (3.28 B): +0.01 .. +0.04   (the main session predicts a visible late gap here)
- D8b16@cos  (4.03 B, bf16 nearest): +0.10 .. +0.25 (stagnation, worse than under constant lr's +0.058)
- D8b16s@cos (4.03 B, bf16 random):  +0.00 .. +0.03
- D8w10 seed 12, constant lr: within ~0.015 of exact seed 12 (seed 11 gave +0.003)
Stats at steps 3900 and 3990: update / own grid cell per tensor kind, and the lr.
If D8w10/D8w12 fail under decay: next the cheapest fix with bytes: k extra remainder bits, or ECO-style error into m.

## 410m / T4 proxy for the decay test (main session, while no big card is free), written 2026-11-29 09:00 BEFORE running
Pythia-410m architecture from scratch, same data, 8 x 512 tokens per step (2 micro-batches on the 16 GB T4), cos decay to
10%, seed 11. Labelled @410m; never compared with 1B numbers. Gaps vs exact@cos@410m on the same T4.
The question is update size vs grid cell, which depends on lr, Adam's normalisation and the weight scale per row, not on
depth; 410m has the same tensor kinds. Predictions, gap at step 4000:
- D8w12@cos@410m: +0.00 .. +0.02 | D8w10@cos@410m: +0.01 .. +0.04
- D8b16@cos@410m: +0.08 .. +0.25 (nearest) | D8b16s@cos@410m: +0.00 .. +0.03
Run time: fp32 on a T4 (~8 TFLOPS, no TF32): ~1e13 FLOP per step -> ~2-3 s/step -> 2.5-3.5 h per run (probe decides).
If one run > ~3 h: only exact, D8w10, D8b16.

## Decay test result 1 (2026-11-30 23:49, L4, 1B, seed 11, cosine 3e-4 -> 3e-5)
- exact@cos: 4.6343 at step 4000 (predicted 4.70-4.78: WRONG, decay helped more than I thought; constant lr gave 4.837 on A100).
- D8w12@cos (3.53 B/weight): 4.6319, gap -0.0024 (predicted +0.00..+0.02: held). Gaps from step 3000 on: -0.003 -0.005 -0.002 +0.001 -0.002.
- End-of-decay stats (lr 3.0e-5, steps 3900 / 3990): matrix update = 0.07 of a 12-bit row cell (median), 100% of
  updates under half a cell; embeddings 0.001 cell; vectors 0.09 cell, 91-92% under half. So EVERY late update is below
  the grid, and random rounding still carries them on average: no stagnation. With nearest rounding they would all be lost.
- D8w10@cos (3.28 B/weight): 4.6374, gap +0.0031 (from step 3000: +0.002 +0.003 +0.003 +0.005 +0.003). Predicted
  +0.01..+0.04: WRONG on the safe side (the main session also expected a visible late gap). End of decay: matrix update
  0.019 of a 10-bit cell (median), 93% under 0.05 cell, 100% under half; embeddings ~0. Random rounding still carries it;
  the extra noise of 4x coarser cells costs at most ~0.003 here (single seed; seed spread 0.006).
- D8b16@cos (bf16 by NEAREST, 4.03 B/weight): 4.7205, gap +0.086, exact reached that loss at ~step 3250 (~750 steps
  lost). Path: -0.025..-0.016 at steps 1000-2500 (better than exact; not explained), then +0.012 (3000), +0.032, +0.056,
  +0.075, +0.086 (4000). Predicted +0.10..+0.25: direction right, size a bit below the range.
  End of decay: matrix update 0.054 of a bf16 cell (median; FINER cells than the 12-bit row cell, 0.071), 93% under
  half a cell -> nearest rounding drops them. The rounding RULE decides, not the number of bits.
- D8b16s@cos (bf16 by RANDOM rounding, 4.03 B/weight): gap -0.011 at step 4000 (from 2500: -0.003 -0.007 -0.008 -0.010
  -0.009 -0.010 -0.011). Predicted +0.00..+0.03: held (slightly better than exact; ~2x the seed spread, single seed).

## Decay group summary (1B from scratch, L4, seed 11, cosine 3e-4 -> 3e-5, 4000 steps; exact@cos 4.6343)
| arm | B/weight (state) | gap at 4000 |
| D8w12 (12-bit rows, random) + bnb 8-bit m, v | 3.53 | -0.002 |
| D8w10 (10-bit rows, random) + bnb 8-bit m, v | 3.28 | +0.003 |
| D8b16 (bf16 nearest) + bnb 8-bit m, v | 4.03 | +0.086 (~750 steps) |
| D8b16s (bf16 random) + bnb 8-bit m, v | 4.03 | -0.011 |
Reading: under lr decay every late update is below half a grid cell; nearest rounding loses them, random rounding keeps
them. bf16 + random rounding (the known fix, Zamirai et al. 2020) works too; our 10-12-bit row format gives the same
quality with 0.5-0.75 B/weight less (12-19%). Not new as a method; new as a measured byte budget. Single seed for all.

## The decisive run: D4b16s@cos (shipped bf16 + SR + torchao AdamW4bit), written 2026-12-01 ~10:50 BEFORE running
Bytes/weight are COMPUTED, not measured (every arm here is emulated in fp32; nothing in these runs measures memory).
Formula, weights + optimizer state, gradient NOT counted (+2 B for a bf16 gradient in every arm):
  D4b16s = 2 (bf16) + 2 x (0.5 + 4/128) = 3.06 B   (smoke test on the L4: torchao 0.18 state = 1.063 B/param for m + v)
  D8w10  = 1.25 + 2 x 1.016 = 3.28 B;  D8w12 = 1.5 + 2.03 = 3.53 B;  D8b16s = 2 + 2.03 = 4.03 B.
Smoke test passed: torchao 0.18.0 imports next to torch 2.14.1 (installed with --no-deps into /content/torchao_pkg,
so the shared env is untouched); OptimState4bit for m and v; small tensors stay fp32 (torchao's rule); a tiny run trains
(6.91 -> 5.46 in 120 steps). It also caught a bug: torchao keeps lr as a tensor and the harness overwrote it (fixed).
Prediction, gap at step 4000 vs exact@cos seed 11 (4.6343): +0.00 .. +0.04, central +0.015.
  Reason: 4-bit block-wise v has coarse levels (~1/8 relative near the block max); with b2 = 0.95 v moves ~5% per
  step, below half a level, so nearest rounding of v can stick (our VE8 lesson); bnb 8-bit v stayed within [0.81, 1.17]
  of the true v, 4-bit should be visibly worse. ECO's FP8 weights broke at 800M - but that was weights, not states.
Decision: gap <= ~0.006 (seed spread) -> the shipped 3.06 B option holds quality and our 10-12-bit weight format buys
  nothing over a flag; the direction closes. Gap clearly above -> ours (3.28 B) keeps quality at 0.22 B more.
- D8w10 seed 12, CONSTANT lr, L4 (vs exact seed 12 on the same L4, 4.8404): 4.8255, gap -0.0149 (early +0.011..+0.018 at
  steps 500-1500, closed by 2500). With seed 11 (+0.003, A100): D8w10 under constant lr is within noise on 2 seeds.
  Note: on this L4 the noise between arms is larger than the A100's 0.006 seed spread (here -0.015 .. +0.018 along one curve).
