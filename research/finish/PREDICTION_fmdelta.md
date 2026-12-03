# FM-Delta and TensorDex measured on our machine: prediction, written 2026-12-03 before the runs

## What is already measured (found while preparing this run)

The summary says "FM-Delta was built but never ran". That was true of round 52 (import failed: `tqdm` missing).
**Round 53 repaired it and ran**: `research/ckpt-pub/results/r53_result-ubuntu-latest.txt` (AMD EPYC 7763, one
thread, FM-Delta commit 23b2d42, every output decoded and compared):

| row of ULPack's Table 2 | FM-Delta measured | FM-Delta published | ours compact | FM-Delta MB/s enc / dec | ours compact MB/s |
|---|---|---|---|---|---|
| Pythia-70m 100k -> 101k | 0.6412 | 0.6412 | 0.5994 | 60 / 45 | 191 / 310 |
| MultiBERTs 80k -> 100k | 0.8116 | 0.8116 | 0.7820 | 85 / 63 | 361 / 663 |
| Amber ckpt_100 -> 101 | 0.4660 | 0.4660 | 0.4095 | 60 / 49 | 203 / 333 |

and three fine-tunes against their base: FM-Delta 0.0980 / 0.2244 / 0.4821 against ours compact 0.0626 / 0.1827 /
0.4374. So three of the six rows have a measured FM-Delta column, equal to the published one to four digits. The
three BLOOM rows (19 pairs of 4.93 GB) were not run.

## What is run

1. `research/finish/fmd_job.py` (mode `fmd`): the round-43 script with FM-Delta added, all six rows, current code.
   Tensors above 2^27 values are given to FM-Delta in pieces of 2^27 (BLOOM's are up to 822 M values and its
   working memory is several times the tensor; the runner has 16 GB). The three small rows have no such tensor.
2. `research/finish/td_job.py` (mode `td`): TensorDex per pair. TensorDex is a hub store; each pair gets a hub of
   its own, the base compressed alone first, and the fine-tune's cost is read as the growth of the hub directory.
   Four pairs: the Instruct pair of round 51 (figure derived from the console: 1.35x = about 74 %), the two light
   SmolLM2 fine-tunes, Qwen2.5-0.5B-Instruct. mlcodec codes the same files (`mlcodec.st.compress_file`).

## Prediction

FM-Delta:
- Control: Pythia 0.6412, MultiBERTs 0.8116, Amber 0.4660 again (same code, same data).
- BLOOM 1k 0.3677, 5k 0.5679, 10k 0.6129-0.6130, each within 0.0005 of the published figure (the pieces may move
  the fourth digit).
- Speed, one thread, the eight BLOOM 10k pairs: FM-Delta 50-90 MB/s encode and 40-70 decode (published 45.9 /
  50.2 on a Xeon 8358), ours compact about 257 / 339: ours 3-5 times faster to encode and 5-8 times to decode on
  the same machine, with files 6 points smaller.
- The size outcome is nearly certain from the three rows already measured; what the run adds is a same-machine
  speed for the headline rows and a complete measured column. No decision depends on it.

TensorDex:
- SmolLM2-360M-Instruct: hub growth 70-78 % of the file (round 51's console said 1.35x); ours 43.7-46.1 %.
- The two light fine-tunes: unknown how TensorDex treats a fine-tune stored in another float type than its base
  (one of them is a float32 file against a bfloat16 base). Guess: 55-85 % of the file; ours 30-60 % of the same
  file as stored (the low halves of a float32 fine-tune are noise, so ours is far above the 6-19 % "as served").
- Qwen2.5-0.5B-Instruct: TensorDex 70-78 %, ours 44.6-47.1 %.
- If the hub's layout does not let the fine-tune's cost be isolated, the figure stays "derived" and the summary
  says why.

## Outcome, TensorDex (run 47089984004, AMD EPYC 9V74, 4 cores, 2026-12-03; `results/td_result.txt`)

TensorDex commit 0fe636c, its default automatic mode (`compress --auto-all`: threshold 0.70, codec tensorx). Each
pair in a hub of its own; the fine-tune's cost is the growth of the hub's `blobs` directory over the hub that
holds the compressed base alone.

| fine-tune against its base | file as stored | TensorDex: hub growth | mlcodec compact | mlcodec fast |
|---|---|---|---|---|
| SmolLM2-360M-Instruct | 723.7 MB bfloat16 | 690.2 MB = **95.4 %** | 316.6 MB = **43.75 %** | 46.06 % |
| smol-sft-test | 723.7 MB float16 | 661.5 MB = **91.4 %** | 266.9 MB = **36.87 %** | 37.43 % |
| Qwen2.5-0.5B-Instruct | 988.1 MB bfloat16 | 852.5 MB = **86.3 %** | 440.5 MB = **44.58 %** | 47.05 % |
| smollm2-360m-e2-pilot-lr1e-5 | 1447.3 MB float32 | not comparable (see below) | 748.4 MB = 51.71 % | 52.24 % |

Speed on the 4-core runner, of the fine-tune file: mlcodec compact encode 164-561 MB/s, decode 238-491; fast
330-856 / 390-1102. TensorDex: `compress` 2-4 s and `pull --verify` 2-3 s per pair (about 300-400 MB/s of the
file), but it recodes only the tensors it selects.

Against the prediction:
- Instruct pairs: I predicted 70-78 % and measured 95.4 % and 86.3 %: WRONG. Cause, read from this run's own
  lines: `ratio=1.35x` on TensorDex's console is the ratio over the tensors it chose to recode ("overall:
  132.0 MiB -> 97.6 MiB" of a 690 MiB model), not over the model. Round 51's "about 74 %" was that console figure
  read as if it covered the whole model. The hub's `blobs` directory went from 1405.3 to 1369.2 MB, which is the
  same 34 MiB. With its default threshold of 0.70 TensorDex leaves about four fifths of an Instruct fine-tune as
  it was.
- mlcodec on the same files: 43.75 / 44.58 % compact as predicted (43.7-46.1, 44.6-47.1).
- The float32 light fine-tune: 51.7 % as predicted (50-65 %: its low halves are noise). TensorDex ingested the
  whole repository there (it holds eight safetensors files: the model, a last checkpoint and six snapshots;
  six sets of tensors were ingested, 8.7 GB), so the growth of its hub (8.5 GB) is not the cost of the one file
  and no figure is given.
- smol-sft-test is a float16 file of a bfloat16 base: 36.87 % as stored. The 18.27 % quoted for it elsewhere is
  "as served" (the fine-tune rounded to bfloat16 first), a different and lossy input.

Two limits of this comparison, stated plainly:
- TensorDex is a hub store with a base chosen per tensor across many models; a hub of two models is not what it
  was built for, and only its default settings were run.
- The file `tensordex pull --verify` writes back is NOT byte-identical to the uploader's `model.safetensors` in
  any of the four pairs (sha256 differs; its own tensor verification passes). It restores tensors, not the file.
  mlcodec restores the file byte for byte in all eight runs. Whether TensorDex's tensors are bit-equal was not
  checked here beyond its own `--verify`.

## Outcome, FM-Delta (runs 47104438373 and 47110653779, five 4-core runners; `results/fmdelta_job0..4.txt`)

FM-Delta commit 23b2d42, built on each runner, one thread, every output decoded and compared. ZipNN was switched off
in these runs (memory); its columns are in `results/ulpack_rows_ours_zipnn_job*.txt` (same code, run 47101057971).

| row (pairs) | FM-Delta measured | FM-Delta published | ours compact (same job) | FM-Delta MB/s enc / dec | ours compact MB/s enc / dec |
|---|---|---|---|---|---|
| BLOOM 10k (8) | 0.6129 | 0.6130 | 0.5504 | 52-77 / 42-64 | 182-351 / 311-547 |
| BLOOM 5k (8) | 0.5679 | 0.5679 | 0.5126 | 53-79 / 43-66 | (same jobs) |
| BLOOM 1k (3) | 0.3677 | 0.3677 | 0.3221 | 65 / 53 | not timed |
| Amber (1) | 0.4660 | 0.4660 | 0.4095 | 60 / 49 | 195 / 327 |
| MultiBERTs (1) | 0.8116 | 0.8116 | 0.7820 | 85 / 64 | 326 / 657 |
| Pythia-70m (1) | 0.6412 | 0.6412 | 0.5994 | 58 / 45 | 181 / 310 |

Against the prediction: sizes equal to the published column to four digits on all six rows (predicted within
0.0005): held. Speed 45-85 MB/s encode, 42-66 decode (predicted 50-90 / 40-70): held. Our compact profile is 3-6x
faster to encode and 5-10x faster to decode on the same runners, with files 3.0-6.3 points smaller. The FM-Delta
column of the ULPack table is now measured, not copied. The first try had lost FM-Delta silently (the module sat
in the working directory, the job ran from another; then one runner's Cython install failed): the job now stops
when the module is required and cannot be imported, and pip retries.
