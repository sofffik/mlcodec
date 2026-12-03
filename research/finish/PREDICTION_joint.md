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

## Outcome (run 47107476736, AMD EPYC 7763, 4 cores; `results/jx_result.txt`; four platforms: `results/form14k1_fourplatforms_*.txt`)

| file | compact before | compact with kind 1 | change | ZipNN | ours - ZipNN | compact decode MB/s 1 thr: before / with / ZipNN |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | 0.6638 | 0.6598 | -0.61 % | 0.6661 | -0.63 pt | 1022 / 683 / 2010 |
| SmolLM2-360M | 0.6629 | 0.6587 | -0.63 % | 0.6654 | -0.66 pt | 1021 / 685 / 2319 |
| Qwen2.5-1.5B | 0.6629 | 0.6587 | -0.63 % | 0.6649 | -0.62 pt | 1028 / 685 / 2255 |
| Qwen2.5-0.5B-Instruct | 0.6638 | 0.6597 | -0.61 % | 0.6660 | -0.63 pt | 1030 / 684 / 2025 |
| NuExtract-1.5-tiny | 0.6632 | 0.6591 | -0.62 % | 0.6655 | -0.64 pt | 1028 / 686 / 2022 |
| SmolLM2-360M-Instruct | 0.6628 | 0.6587 | -0.63 % | 0.6653 | -0.66 pt | 1015 / 684 / 2322 |
| YarnGPT2 | 0.6507 | 0.6455 | -0.80 % | 0.6547 | -0.92 pt | 1024 / 683 / 2290 |
| Qwen2.5-1.5B-Instruct | 0.6629 | 0.6587 | -0.63 % | 0.6649 | -0.62 pt | 1030 / 685 / 2268 |

(of raw; every output decoded and compared; 89-99.8 % of the large blocks took the kind)

Against the prediction:
- Size -0.61..-0.80 % on all eight (predicted -0.45..-0.65): held, YarnGPT2 above the range.
- Below ZipNN by 0.62-0.92 points on all eight (predicted 0.6-0.9): held. On single bfloat16 files the compact
  profile now has a size edge over ZipNN instead of a tie.
- Decode of the compact profile 0.64-0.67x of what it was (predicted 0.65-0.85): at the bottom of the range.
- Encode 1.04-1.15x, i.e. FASTER (predicted 0.80-0.95x: WRONG). Cause NOT measured (no phase timing was taken);
  the likely one, read from the code: the old compact single form builds four histogram rows and a cost estimate for
  the fast path before it codes, kind 1 one histogram and one estimate, with the five raw bits packed in the same pass.
- Against ZipNN the compact profile decodes at 0.29-0.34x of ZipNN's speed on one thread (0.23-0.32x on four): a
  size-for-speed trade, stated as such. The fast profile is the speed answer: 0.6531-0.6662 of raw (ZipNN is
  0.0001 smaller on six files, equal on one, 0.0016 larger on YarnGPT2) at 1.67-1.96x ZipNN's decode on one thread
  and 1.27-1.80x on four for seven files. On YarnGPT2 the fast profile decodes at 0.88x / 0.67x of ZipNN's speed
  with a smaller file: 160 of its 466 blocks fell back to the compact coder (form 1), because prefix codes would
  have cost more than 3 % on them.
- Four platforms: the digest of coded bytes of fixed inputs, now including a kind-1 case, is 6d5ff9fc0688b7e1 on
  Linux x86-64 and ARM64, macOS ARM64, Windows and the laptop; 20 of 20 test files on Linux x86-64 (19 of 20 elsewhere,
  the one needing torch); sanitizers 0 reports.

Decision by the rule above: the gain is >= 0.4 % on all eight and the decode cost within 0.6x: kept on the branch
as the compact profile's form for trained bfloat16 weights. Format addition: needs the author's word before `dev`.
