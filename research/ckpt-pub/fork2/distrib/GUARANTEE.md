# Damage of rounding a checkpoint change, known in advance - the rule as a user would use it (2026-11-30, fork 2)

Source data (no new runs): g11 / g13 / g14, recorded in memory lossy-checkpoint-resume-test.md
(results\g13_result-ubuntu-latest.txt, g14_result-ubuntu-latest.txt; scripts delta_tensor13.py / delta_tensor14.py).

## What was measured
A checkpoint stores the CHANGE of the weights since the previous checkpoint, rounded with step q_t per tensor (random
rounding), chained over 3 changes. Damage = held-out loss jump after restoring, mean over 8-12 random roundings,
40 held-out batches. Prediction: P = sum_t n_t F_t q_t^2 / 12, F_t = the tensor's mean squared gradient, read from
Adam's second moment v (already in the checkpoint). K = measured / predicted.

| model | lr | rule | bits / weight / change | measured jump | K |
|---|---|---|---|---|---|
| Pythia-70m | 1e-5 | uniform q | 0.55 | +0.0063 +- 0.0007 | 36 |
| Pythia-70m | 1e-5 | per tensor (v) | 0.62 | +0.0048 +- 0.0008 | 65-67 |
| Pythia-70m | 3e-5 | uniform q | 0.77 | +0.0080 +- 0.0010 | 44 |
| Pythia-70m | 3e-5 | per tensor (v) | 0.82 | +0.0032..0.0036 +- 0.0013 | 39-43 |
| Pythia-160m | 1e-5 | uniform q | 0.57 | +0.0025 +- 0.0007 | 31 |
| Pythia-160m | 1e-5 | per tensor (v / calibration) | 0.58 | +0.0015..0.0016 +- 0.0006 | 32-33 |
All at q = 1e-3. K spans 31-67: geometric middle 45, every case within a factor 2.2 of it.

## The rule
Forward (bytes -> damage):  expected loss increase  dL ~= 45 x sum_t n_t F_t q_t^2 / 12,  true value within x/ 2.2.
  The bytes for a given q are not predicted but MEASURED: code the change at that q (cheap, exact).
Inverse (allowed damage -> step -> bytes): allowed increase dL (e.g. k training steps x the loss drop per step from
  the training log; ~1e-4 per step in the 70m fine-tune), uniform step q = sqrt(12 dL / (45 x sum_t n_t F_t)), then
  code the change at q and read the bytes. To be safe on the 2.2x spread: use q / 1.5 (damage / 2.2).
In plain numbers (70m/160m fine-tune, lr 1e-5): q = 1e-3 -> ~0.6 bits per weight per change, costs 0.0015-0.0063 loss
  (~15-60 training steps); q = 1e-4 -> ~1.25 bits, predicted 100x less damage (< 1 step).
Input the rule needs: Adam's v (in the checkpoint), the change itself, the chosen q, and the loss drop per step (from
  the training log) only to express damage in steps.

## Where it holds - and where it does not
Verified: Pythia-70m and Pythia-160m (one family), continued training / fine-tuning, AdamW, lr 1e-5 and 3e-5,
  chains of 3 changes, uniform and per-tensor steps, ONE step size q = 1e-3.
NOT verified:
  - the q^2 law itself: K was measured at q = 1e-3 only. An earlier, different scheme (g5: step-scaled change, single
    rounding) saw almost nothing up to q = 1e-4 and then a CLIFF of +0.05 at q = 3e-4 at both lr - not q^2. The inverse
    rule extrapolates in q and is therefore the weakest part.
  - from-scratch training, models > 160m, other optimizers (SGD, Lion, Adafactor), other families, longer chains,
    other gaps between checkpoints, and per-step rounding DURING training (the 1B decay runs are that other regime).

## The one cheap run that extends it to from-scratch 1B
Inside the big_scratch.py exact@cos run already queued (no extra training): at steps 2000 and 3900 take the change
since step-250 earlier, round it at q in {3e-4, 1e-3, 3e-3} per tensor from v, 8 random roundings each, measure the
held-out jump on 40 batches, restore the exact state, continue. ~1000 forward passes ~= 15 min of L4 per probe point.
It answers both open points at once: K for from-scratch 1B at two lr levels of the cosine, and whether damage scales
as q^2 (3 q values) or has a cliff.

## Prior art for the GUARANTEE itself (subagent, 2026-11-30; full texts unless marked)
Nobody found that predicts, BEFORE measuring, the loss increase from compressing a checkpoint or optimizer state from the
optimizer's own state and reports predicted-vs-measured within a stated factor. What exists:
- Loose bounds: AC-GC (NeurIPS'21, activations): loss <= (1+e^2)L, allowed +50%, measured < 2% -> >= 25x slack.
  ExCP (2024): Adam regret bound with v at pruned entries, no numbers. LC-Checkpoint, 4-bit states (convex SGD bound): not checked.
- Same functional form, ranking only: HAWQ-V2/V3 (sum Tr(H) ||Q(W)-W||^2), FIT (Fisher trace x noise power; rank
  correlation 0.4-0.98 with accuracy, Fisher computed separately, not from Adam's v), AdaRound (correlation).
- Measure then add: DeepSZ (per-layer measured drops summed; "linear relationship" under 2%, no error figure), OBC,
  Check-N-Run (lookup table), Inshrinkerator.
- "Negligible" after the fact: 8-bit Adam, 4-bit states, BitDelta, Delta-CoMe, ExCP.
- Predicted vs measured, numerically: PQI (2025, Llama-3.2-1B, 4-bit): empirical-Fisher second-order terms are
  >10x BELOW the measured increase. Q-PACE (Oct 2026): L ~ L_high + sum a_i MSE_i, a_i FITTED from perturbations, r >= 0.97.
  OBD 1989 / WoodFisher: plots, no error figure. Scaling Laws for Precision: in-sample fit, many runs.
Reading: our raw formula also under-predicts (K = 31-67), like PQI's; what is new is that ONE constant holds within 2.2x
across 2 models, 2 lr, 2 rules, with F taken free from Adam's v. Present it as "calibrated within ~2x after one
constant", not as first-principles.
Untested explanation (subagent's, checked against our setup): Adam's v is the second moment of the MINIBATCH-mean
gradient ~ per-example Fisher / effective batch, so K should be ~ the effective batch. Our batch: 2 sequences x 64
tokens = 128 tokens; K 31-67 lies between 2 and 128 - consistent, not proof. Test: rerun g13 with 2x and 4x the batch;
K should scale by 2x and 4x. If it does, the constant is gone and the rule becomes dL ~= B_eff x sum n F_v q^2 / 12.
