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
