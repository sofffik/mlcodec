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
