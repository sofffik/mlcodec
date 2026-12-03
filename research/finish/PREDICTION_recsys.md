# Optimizer rules on sparse-gradient training, and an affine predictor for dense state: prediction, 2026-12-03, before the run

## Why

`FINDINGS.md` section 2: the optimizer rules give 6 points on a small fine-tune and nothing on dense 6.9B
pretraining, and were never measured where they should matter most - large embedding tables where most rows get
no gradient in a step. Section 3 lists one untested shape for dense state: a per-tensor affine form `a*v + b`.

## What is run

`research/finish/recsys/rec_job.py` (written by a helper agent to my brief; I read it, ran its smoke test on the
current build and checked the switch it uses: `torch_save(..., predict=False)` against the default `predict=True`).
Free 4-core runner, CPU torch.

- Part 1, measured through the shipped package, compact profile: a click model (26 hashed categorical features,
  embedding tables of at most 4 M rows x 16, a small MLP) on three parts of one day of the Criteo 1TB click logs
  (Hub data set `criteo/CriteoClickLogs`, licence CC BY-NC-SA 4.0: non-commercial, used here for a private
  measurement only). Optimizers: dense Adam, AdamW (weight decay 0.01), Adagrad, SparseAdam (+ Adam for the MLP).
  Full checkpoints at steps s, s+1, s+10, s+100; each later one saved against step s with the rules off, with the
  rules on, and alone; sizes per part, save and load time, every tensor compared after loading; ZipNN's delta of
  the same tensors as a reference.
- Part 2, EMULATED (the predictor is not in the format): for dense tensors, `a` and `b` fitted per tensor, the
  new tensor coded against `float32(a)*old + float32(b)` and against `old`. On the MLP of the Adam and AdamW runs
  and on Pythia-70m continued for about 110 AdamW steps on WikiText-2.

The smoke run on synthetic clicks (megabyte-sized state, not a result) already shows the shape: Adam -43 / -27 /
-6 %, AdamW -68 / -59 / -31 %, SparseAdam -3 / -1 / -0 %, Adagrad 0, affine worse on every tensor.

## Prediction for the real run

Size of the whole checkpoint delta, rules on against rules off, at gaps of 1 / 10 / 100 steps:

| optimizer | predicted change | reason |
|---|---|---|
| dense Adam | -25..-45 % / -20..-40 % / -5..-25 % | rows touched before step s and not in the gap have m and v multiplied by beta each step: replayed exactly. Their weights still move (m is not zero) and are not predicted. Rows never touched are all zero and cost nothing either way |
| AdamW | **-50..-80 %** at 1 and 10, -30..-60 % at 100 | weight decay multiplies EVERY weight, the never-touched rows included (most of a click model's rows): a plain delta pays several bits for each, the replay pays nothing |
| SparseAdam | 0..-3 % | untouched rows are bit-identical already |
| Adagrad | exactly 0 | no decay, no momentum: untouched rows do not change; the rule is never chosen |

- Embedding parts carry all of the gain; the MLP parts change by less than 1 % under every optimizer.
- Cost: save time +50..+300 % where rules are chosen (the smoke run showed that order; the earlier fine-tune
  figure was +20-31 %), load time +10..+150 %.
- ZipNN's delta: larger than our plain delta in every row.
- Affine, dense tensors: not smaller than the plain delta on weights and first moments (0 tensors won by more
  than 1 %); on second moments at most a few tensors and under 5 % in total at any gap. Reason: v_new = beta2^K *
  v_old + a sum of squared gradients that differs per value; one (a, b) per tensor removes the common factor but
  the residual keeps the same number of unpredictable low bits, and scaling by a non-power-of-two `a` scrambles
  the low mantissa bits that the plain delta keeps aligned.

## What changes with the outcome

- If AdamW / Adam on embedding tables gain as predicted: the summary's "never chosen on dense pretraining, not
  measured on recommender-style models" becomes a measured row, with its save-time cost next to it, and the rule
  stays a per-tensor measured choice.
- If the gain on real click data is under 10 % for dense Adam and AdamW: the smoke shape came from the synthetic
  id distribution; find which rows were touched (the job prints the fractions).
- If the affine form wins anywhere by more than 5 %: it becomes a candidate rule; otherwise that open shape is
  closed with a number.

## Outcome (run 47108261384, AMD EPYC 9V74, 4 cores, three seeds; `results/rec_result.txt`)

Data: 2.30 M clicks of Criteo day 2015-02-15, 26 tables with 2.32 M rows x 16 (37.2 M embedding values), MLP
512x256; warm-up 200 steps, batch 4096. Rows with no gradient in the gap: 99.0 / 94.7 / 72.7 % at 1 / 10 / 100
steps; rows never seen since step 0: 54 / 53 / 38 %. Every file read back bit for bit (all 36 per seed).

Whole checkpoint, % of raw float32, mean of three seeds (the spread between seeds is under 0.15 points):

| optimizer | gap | alone | plain delta | delta with rules | rules vs plain | save / load time |
|---|---|---|---|---|---|---|
| Adam | 1 / 10 / 100 | 56.0 / 56.9 / 65.7 | 23.3 / 29.1 / 47.4 | **7.2 / 11.6 / 32.7** | -69 / -60 / -31 % | +19..+40 % / +4..+47 % |
| AdamW | 1 / 10 / 100 | 56.0 / 56.9 / 65.7 | 28.2 / 36.0 / 54.3 | **7.4 / 11.6 / 32.8** | -74 / -68 / -40 % | +24..+69 % / +7..+82 % |
| SparseAdam | 1 / 10 / 100 | 54.6 / 55.5 / 63.9 | 1.52 / 5.53 / 25.9 | 1.45 / 5.46 / 25.9 | -4.8 / -1.2 / -0.3 % | +2..+10 % |
| Adagrad | 1 / 10 / 100 | 62.1 / 62.8 / 68.8 | 1.37 / 5.28 / 25.2 | same | 0 (never chosen) | +-noise |

Against the prediction:
- Adam: -69 / -60 / -31 % against the predicted -25..-45 / -20..-40 / -5..-25 %: WRONG, the gain is about twice
  what I wrote. Cause: I priced the rows touched before step s but not in the gap as "m and v replayed, weights
  not". But m and v are two thirds of their state, and in a plain delta each of them changes in every step for
  every such row (a multiplication by beta1 or beta2 moves every mantissa), while the weight of such a row moves by
  lr * m / sqrt(v), a few low bits. The replay removes the expensive part.
- AdamW: -74 / -68 / -40 %: inside the predicted ranges. With the rules the two optimizers cost the same (7.4
  against 7.2 %), so the rules recover what weight decay adds to a plain delta.
- SparseAdam -4.8 % at one step (predicted 0..-3 %): slightly more; at 10 and 100 steps as predicted. Adagrad 0:
  as predicted.
- Save time +19..+69 % where rules are chosen (predicted +50..+300 %: the cost is LOWER than predicted, in the range
  measured earlier on a fine-tune), load +4..+82 %.
- Affine per-tensor predictor on the dense (MLP) tensors: larger than the plain delta in total for every kind and gap
  (+1.3..+25 %); the best per-tensor choice saves at most 1.7 % (second moments at one step, one seed), mostly
  0.00-0.03 %. Predicted "no gain beyond 5 %": held. That open shape for dense state is closed with a number.
- Not measured in this run: ZipNN's column (its install on the runner failed silently: `zipnn no`); the Pythia part
  of the affine test failed on a parameter name (fixed; re-run as mode `reclm`, outcome below).
- Data licence: CC BY-NC-SA 4.0; used for a private measurement.

What it changes: the summary's "optimizer-rule prediction gives nothing on dense pretraining; not measured on
recommender-style models" gets its measured half: on a click model with embedding tables the rules cut a dense
Adam or AdamW checkpoint delta by 60-74 % at 1-10 steps (to 7-12 % of raw) and 31-40 % at 100 steps, at +19-69 %
save time; nothing for SparseAdam or Adagrad, whose untouched rows do not change.

## Outcome, affine predictor on a real language model (run 47110915889, AMD EPYC 7763; `results/rec_lm_affine_result.txt`)

Pythia-70m (step 100000, float32) continued for 130 AdamW steps on WikiText-2 with a fresh optimizer state, checkpoints
at s = 30 and 1 / 10 / 100 steps later; bits per value, plain delta against `a*old + b` fitted per tensor (emulated):

| kind | gap 1 | gap 10 | gap 100 |
|---|---|---|---|
| weights, affine in total / best per tensor | -0.14 / -0.52 % | -1.24 / -1.24 % | -1.44 / -1.44 % |
| first moments | +59 / -0.00 % | +49 / -0.00 % | +33 / 0.00 % |
| second moments | +80 / -0.00 % | +61 / -0.01 % | +38 / -0.07 % |

The only gain is on weights, 0.5-1.4 %, and it sits in the two embedding matrices (a = 0.99988-0.99999, b near 0):
that is weight decay, which the shipped rules already model per tensor ("changed values multiplied by one number").
On the moments the best choice per tensor is the plain delta. Predicted "no gain beyond 5 % on any kind": held.
The open shape `a*v + b` for dense state is closed: it adds nothing the shipped rules do not already find.
