# Modes 11 and 12 in the fast profile: prediction, written 2026-12-03 before the run

## What is known (raw files already in the repository)

`research/ckpt-pub/results/r53_result-ubuntu-latest.txt` (AMD EPYC 7763, one thread), light fine-tune
`trantam31/smollm2-360m-e2-pilot-lr1e-5` against its base, four historical builds:

| build | fast: size | fast: encode / decode MB/s | compact: size |
|---|---|---|---|
| A = 0.2.9 | 0.0666 | 178 / 339 | 0.0666 |
| B = + wrappers | 0.0666 | 190 / 343 | 0.0666 |
| C = + modes 11, 12 | 0.0997 | 572 / 876 | 0.0666 |
| D = + mode 13 (shipped) | 0.0936 | 527 / 907 | 0.0626 |

So "the fast profile is 40 % bigger than 0.2.9 was" is true, and the same line shows why: in 0.2.9 the fast
profile wrote the COMPACT coder's blocks for this model (same size, same speed as compact), because its prefix
codes were more than 3 % larger and the encoder fell back to rANS. Modes 11 and 12 are what made the fast profile
fast on such data: decode 2.7 times, encode 3 times, at +2.7 points of raw.

Reading the encoder (`enc_coded` in `src_c/fdl4.c`): in the fast profile a byte form is taken whenever it
applies, with no comparison against the delta coder. Mode 12 is bounded at 2 bits a value plus a side list (at
most 1 value in 64); mode 11 needs at least half of the values unchanged.

## What is run

`research/finish/m1112_job.py`, free 4-core runner, five real fine-tunes against their bases as served
(bfloat16): the three of rounds 50 / 52 / 53 and two of round 45 (`numind/NuExtract-1.5-tiny`, where round 45
showed fast 11.63 % against compact 7.86 %, and `Qwen2.5-0.5B-Instruct`). Seven builds of the current source that
differ only in the encoder's choice (no format change; every output is decoded by the shipped build): shipped,
no byte forms, a tolerance of 3 / 10 / 25 / 50 %, and "byte form only if smaller or the delta coder fell back to
rANS". Size, encode and decode speed on 1 and 4 threads; compact and `auto` for 20 / 200 / 1000 MB/s as
reference points.

## Prediction

1. lr1e-5: shipped 0.0936; no byte forms 0.0666 with decode about 2.7 times slower. Tolerances 3, 10, 25 % give
   the same file as "no byte forms" (the byte form is about 40 % larger on nearly every block); 50 % gives the
   shipped file. The "smaller or rANS" rule gives the shipped file.
2. NuExtract-1.5-tiny: shipped about 0.116, no byte forms about 0.08, decode 2-3 times slower.
3. smol-sft-test and both Instruct models: all seven builds within 0.5 % of each other in size.
4. Break-even: the shipped file loads sooner than the smaller one from any storage faster than 15-60 MB/s on one
   decoding thread, 60-250 MB/s on four.
5. So no tolerance between 3 and 25 % is a compromise: each one is either "no byte forms" or "shipped". The gate
   by measurement already exists as profile `auto`.

## What changes with the outcome

- If 1-5 hold: keep the shipped rule, label modes 11 / 12 in every document as a decode-speed trade of the fast
  profile with its measured price (points of raw, not percent of a small file) and its bound; point size-first
  users to `compact` and storage-aware users to `auto`. No code change beyond the refactor.
- If some tolerance keeps at least half of the decode gain for less than half of the size cost: make it the rule.
- If a model shows the shipped rule larger AND not faster: gate that case (that is what build P tests).

## Outcome (run 47089944803, AMD EPYC 7763, 4 cores, 2026-12-03; `results/m1112_result.txt`)

| fine-tune (values equal to the base) | fast, shipped | fast, no byte forms | tolerance 3 / 10 / 25 % | tolerance 50 % | smaller-or-rANS | compact |
|---|---|---|---|---|---|---|
| lr1e-5 (76.1 %) | 0.0936, decode 893 MB/s | 0.0701, 349 | 0.0698-0.0699, 349 | 0.0933, 882 | 0.0935, 898 | 0.0626, 337 |
| NuExtract-1.5-tiny (82.7 %) | 0.1163, 756 | 0.0857, 338 | 0.0848-0.0854, 334-344 | 0.1103, 610 | 0.1163, 758 | 0.0786, 336 |
| smol-sft-test (34.7 %) | 0.1934, 897 | 0.1934, 893 | 0.1934 | 0.1934 | 0.1934 | 0.1827, 337 |
| SmolLM2-360M-Instruct (2.6 %) | 0.4605, 783 | 0.4605, 784 | 0.4605 | 0.4605 | 0.4605 | 0.4374, 336 |
| Qwen2.5-0.5B-Instruct (2.1 %) | 0.4705, 768 | 0.4705, 767 | 0.4705 | 0.4705 | 0.4705 | 0.4457, 337 |

(sizes of raw; decode MB/s on one thread; every output decoded by the shipped build and compared)

Against the prediction:
1. lr1e-5: shipped 0.0936 as predicted; "no byte forms" is 0.0701, not the 0.0666 I wrote. 0.0666 was version
   0.2.9, whose fast profile wrote compact blocks for the whole model; the current delta coder keeps its fast
   blocks wherever they are within 3 % and so lands 5 % above compact's older figure. Decode 2.56x (predicted
   about 2.7x). Tolerances and the smaller-or-rANS rule behave as predicted.
2. NuExtract: 0.1163 against 0.0857, decode 2.24x: as predicted.
3. The three other models: identical files in all seven builds: as predicted.
4. Break-even storage speed: 13 and 19 MB/s on one decoding thread (predicted 15-60), 21 and 34 MB/s on four
   (predicted 60-250: WRONG, too high). Cause: I divided the saved decode time by the thread count. On this
   4-core runner both decoders gain only about 1.6x from one thread to four (893 -> 1413 and 349 -> 544 MB/s), so
   the saved time shrinks by 1.5x, not 4x.
5. No tolerance from 3 to 25 % is a compromise: held. 50 % on NuExtract is a partial one (+28.7 % for 1.8x) and
   equals the shipped file on lr1e-5.

Not predicted, found in the same table: the byte forms cost ENCODE time when they are tried and rejected.
smol-sft-test: shipped 319 MB/s against 652 without them; the two Instruct models 519 / 579 and 495 / 548. A
cheaper first look (the bit count on the sample before the full pass) would remove most of it. Not done; it
changes speed only.

Decision, by the rule written above before the run: the shipped rule stays; modes 11 and 12 are labelled a
decode-speed trade of the fast profile in `README.md`, `STATUS.md`, `FINDINGS.md` and `docs/RESULTS.md`, with the
price (+2.4-3.1 points of raw on light fine-tunes, nothing elsewhere) and the bound (about 2.3 bits a value).
The encoder choice without them already exists and needs no format change: profile `2` writes the same bytes as
the "no byte forms" build (checked on ten blocks of both widths). Size first: `compact`. By storage speed: `auto`.
