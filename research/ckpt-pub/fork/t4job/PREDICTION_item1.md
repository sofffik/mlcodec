# Item 1 prediction (written 2026-11-30 before running): lossy delta checkpoints FROM SCRATCH

Setup: Pythia-160m architecture trained from scratch on WikiText-103 (lr 6e-4, warm-up 100, betas 0.9/0.95, wd 0.1,
16x512 tokens), a checkpoint every 100 steps written as a CLOSED-LOOP rounded change (w_saved = w_prev_saved + q*round
((w - w_prev_saved)/q)), and training RESUMED from the saved state at every checkpoint (the worst case). Two data orders.

What I expect, with the reasoning:
- Size: from scratch the weights move ~lr x steps ~ 6e-2 per 100 steps early, so at q = 1e-4 the integers are in the
  hundreds: ~9-10 bits per weight per change (fine-tunes at lr 1e-5 needed 1.25-1.8). At q = 1e-3 ~6-7 bits. So from
  scratch the weight part is ~20-30% of fp32, not the ~4% seen on fine-tunes. The 1.3-3.4% whole-checkpoint figure does
  NOT transfer to pretraining; I expect ~25-35% for weights + dropped m + row x column v.
- Damage: the fine-tune cliff sat at an ABSOLUTE q of 3e-4. From scratch each step moves weights ~60x more, so rounding
  noise of the same absolute size is relatively smaller; I expect q = 3e-4 to be harmless here and the cliff to move up
  to ~1e-3..3e-3. Dropping m from scratch is KNOWN to cost (fork 2: +0.29..+0.38 at 800 steps), so the "full package"
  variant (m dropped) will lag; with m kept (rounded to bf16) it should not.
- Decision this changes: if q ~1e-3 is free from scratch, a lossy profile is worth building for pretraining too (at
  ~6-7 bits/weight, ~4-5x smaller than fp32 lossless-delta's ~70%); if the cliff stays at 3e-4, the lossy profile is a
  fine-tuning product only.
