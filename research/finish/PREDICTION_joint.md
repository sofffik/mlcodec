# Form 14, kind 1: the top mantissa bits coded with the exponent. Prediction, written 2026-12-03 before the run

**On branch `finish` only; a format addition (the second kind of the same new block form); it waits for the
author's word.**

## Why

One file alone we only tie ZipNN (bfloat16: 65.07-66.39 against 65.48-66.62 % on the eight files of round 58b;
float32 83.15 against 83.16 %). The ideas register holds one measured item above the noise that was never built:
`research/codec_free/wctx_result.txt` (Qwen2.5-0.5B, 74.5 M weights of five layers, ideal code lengths with the
table cost counted): the top three mantissa bits given the exponent save 0.0685 bit a value (0.65 % of the file),
all seven bits 0.0775 (0.73 %). Everything else tried there (row and column medians, exponent given neighbours,
pairs of matrices) was below 0.01 bit or negative. The cause is plain: weights are roughly bell-shaped, so inside
an exponent bin the density falls from the low end to the high end, more steeply for the large exponents.

## What was built

`enc_joint16` / `dec_joint16` / `rans_put` / `rans_get` in `src_c/fdl4.c`, compact profile only, 16-bit blocks of
4096 values or more without a reference. Symbol = (exponent, top three mantissa bits) for the exponents that each
hold at least 1/256 of the block (at most 24 of them), the exponent alone for the rare ones (their three bits go to
a side stream: splitting a rare exponent eight ways would waste the precision of a 2048-step table); one static
rANS table; four mantissa bits and the sign raw, five bits a value. The encoder takes it only when its estimate
saves at least a fiftieth of a bit a value. The fast profile is untouched. Layout in `SPEC.md`.

Laptop check on synthetic normal weights (not a result, only that it works): 10.5516 -> 10.4778 bits a value
(-0.70 %), every value restored.

## What is run

`research/finish/jx_job.py`, free 4-core runner: the eight bfloat16 files of round 58b; the compact profile with
and without the kind (two builds of the same source), the fast profile, ZipNN; 1 and 4 threads; every output
decoded and compared; blocks counted by form.

## Prediction

- Size: compact 0.45-0.65 % smaller on each of the eight files (real weights gave 0.65 % as an ideal figure on 2-D
  matrices; the rANS table has 2048 steps, blocks carry their own tables, and embeddings and small tensors gain
  less). So about 64.7-66.0 % of raw where it was 65.07-66.39, and 0.6-0.9 points below ZipNN on all eight (it
  was 0.2-0.4).
- Nearly all large blocks take the kind (over 90 % of the bytes).
- Decode of the compact profile: 0.65-0.85x of what it was (the rANS pass is the same; a pass that unpacks five
  bits a value and looks up the symbol replaces a byte copy). Encode 0.8-0.95x.
- Against ZipNN on speed: the compact profile was already slower to decode than ZipNN on single files in round 58b
  (563-766 against 1262-1302 MB/s, one thread). This kind makes that worse, not better. It is a size edge bought
  with decode speed, and it is stated as such; the row stays "smaller, slower".

## What changes with the outcome

- If the size gain is 0.4 % or more on at least seven of eight files and the decode cost is within 0.6x: keep it
  on the branch as the compact profile's form for trained weights and report the edge with both numbers.
- If the gain is under 0.3 % on real files: the ideal figure did not survive the coder (table precision, block
  tables); measure which, do not keep it.
- If the decode cost is beyond 0.6x: look at the unpack loop before deciding.
