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
