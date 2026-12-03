# mlcodec against ZipNN, every row on one machine: prediction, written 2026-12-03 before the run

`research/finish/zn_job.py` (written by OpenCode from `zn_SPEC.md`; reviewed by me: the timing excludes building
ZipNN's input buffers, every decode of both coders is compared with the input, sizes now to three decimals; job 1 =
the BLOOM pair alone, job 0 = all else, so the two coders of a row always share a machine). Build of branch
`finish` (form 14 kinds 0 and 1 included: the compact profile of a bfloat16 file is the joint-symbol form).

Rows: bfloat16 / float16 / float32 / float32-holding-16-bit single files; four delta pairs (bfloat16 fine-tune,
Pythia float32 and the same pair cast to float16, MultiBERTs float32) and a BLOOM 10k pair; one call per tensor
("tensors") and the whole model through `save_state` / `load_state` ("module", ZipNN has no such call: its tensor
figures stand in); 1 and 4 threads; fast, compact, auto.

The records that say ZipNN is ahead, and what I expect now:
1. 16-bit single decode at 4 threads, 8062 against 9667 MB/s (round 12, before the planes layout). Today's
   eight-file run (`results/jx_result.txt`) already shows fast 5649-7517 against ZipNN 3955-5189 at 4 threads on
   bfloat16. Expect fast 1.3-1.9x ZipNN's decode on bfloat16 and float16 singles at 1 and 4 threads; record 1 is
   stale.
2. Whole bfloat16 model through the module: single decode 0.88-0.95x, delta encode 0.82x (round 24, version
   0.2.8). Expect module single decode 1.0-1.6x now; module delta encode of the fast profile 0.8-1.3x (the module
   adds a digest and a file write that ZipNN's per-tensor figure does not carry). Most likely place for a LOSS.
3. One thread on the ULPack pairs, compact against ZipNN: compact decodes slower (311-551 against 499-821 MB/s on
   today's BLOOM runs) with files 3-6 points smaller: a TRADE, not a loss; fast is smaller than ZipNN on every
   BLOOM pair and decodes 0.6-5x of ZipNN's speed.

Size: singles within 0.05 points of ZipNN for fast (ties), compact 0.2-0.7 points smaller (bfloat16 0.6-0.7 with
form 14 kind 1); deltas 4-10 points smaller for every profile.

Verdicts: no LOSS row except possibly in "module" mode (single files at 4 threads, where size ties and the module's
file write and digest are counted on our side only): 0-4 LOSS rows, all of that kind. Every TRADE row is "ours
smaller, compact slower to decode".

## Outcome (run 47111295769 job 0, AMD EPYC 9V74, 4 cores; `results/zn_result_job0.txt`; ZipNN 0.5.4)

128 rows: 1 WIN, 88 TRADE, 7 LOSS. Job 1 (the BLOOM pair) lost its runner to memory (both models, ZipNN's copies and
ours in 16 GB); the BLOOM pairs against ZipNN on one machine are in `results/ulpack_rows_ours_zipnn_job*.txt`
(run 47101057971, one thread: ZipNN smaller than none of our profiles, decodes 499-821 MB/s against our compact
311-551 and fast 393-3203).

| data | ours fast - ZipNN, size | fast decode / ZipNN decode, 1 / 4 threads | compact - ZipNN | compact decode / ZipNN |
|---|---|---|---|---|
| bfloat16 single (Qwen2.5-0.5B) | **+0.008** (LOSS) | 1.41x / 1.58x | -0.633 | 0.37x / 0.34x |
| float16 single | -0.023 | 1.01x / 0.92x | -0.123 | 0.42x / 0.47x |
| float32 single (GPT-2) | -0.232 | 0.54x / 0.55x | -0.355 | 0.43x / 0.44x |
| float32 holding 16-bit values (Pythia) | -0.288 | 0.70x / 0.73x | -0.363 | 0.50x / 0.52x |
| bfloat16 fine-tune against base | -7.200 | 0.79x / 0.78x | -9.506 | 0.36x / 0.35x |
| Pythia pair, float32 | -4.694 | 0.57x / 0.70x | -5.123 | 0.33x / 0.41x |
| Pythia pair, float16 | -7.112 | 0.46x / 0.74x | -7.978 | 0.18x / 0.27x |
| MultiBERTs pair, float32 | -0.963 | 0.60x / 0.71x | -2.797 | 0.45x / 0.53x |

(points of raw; "tensors" mode, one call per tensor; the "module" rows add our file write and digests and are
slower still)

The seven LOSS rows are all the bfloat16 single file, profiles fast and auto (auto writes the fast profile's blocks
there; its encode tries both profiles). Phase measurement (`zdiag_job.py`, `results/zdiag_result.txt`): ZipNN is
76,795 bytes smaller on 988 MB. Our fixed costs on that file: code-length tables 78,514 bytes, eight segment lengths
per block 19,520, stream headers and per-block index with 64-bit checksums 21,100; 121 tiny tensors (0.1 MB) cost
24,357 bytes more than ZipNN's. The coded plane itself is 1.6 % above its order-0 entropy (2.656 against 2.614 bits
a value). So the whole gap is smaller than the tables we store per block, and a fourth of it is the checksum index
ZipNN does not keep. A fix is a format change (lengths in four bits, merged tables for small tensors) for 0.012 % of
the file; not done, because it is below the size the author asked to bother with; decision hers.

Against the prediction:
1. 16-bit single decode: bfloat16 1.41-1.58x ZipNN (held); float16 1.01x / 0.92x (predicted 1.3-1.9x: WRONG).
2. Module mode: bfloat16 single decode 1.44x at one thread (held), 0.94x at four (predicted 1.0-1.6: WRONG); the
   module adds a file and digests that ZipNN's figure does not carry.
3. Deltas and float32 singles: I predicted nothing about speed and wrote "ours faster on float32" into the summary
   earlier. Measured: ZipNN decodes 1.3-2.2x faster than our fast profile on every delta and 1.8x on float32
   singles, with files 0.2-9.5 points larger.

Post-mortem of 3 (`zmeth_job.py`, `results/zmeth_result.txt`, same machine type, same data): the records came from
round 12, which coded the whole checkpoint as ONE buffer. Measured both ways now: ZipNN decodes 1.4-1.6x faster when
called once a tensor than once on the whole buffer (GPT-2 single 1834 -> 2834 MB/s, Pythia pair 634 -> 914 at one
thread); ours is the same either way (2142-2384 and 821-841). On one buffer our fast profile beats ZipNN on the
pair (1776 against 880 MB/s at four threads, the round-12 picture); one call a tensor, in this run, it still does at
four threads (1741 against 1270) and not at one (841 against 914). A second puzzle stays open: zn_job measured
ZipNN on the same calls 1.6x faster again (2500 against 1270 MB/s on the pair at four threads, 4469 against 2834 on
GPT-2 at one) while ours did not move (1753 against 1741, 2415 against 2384); same machine type, cause not found.
So ZipNN's per-tensor decode speed on float32 is uncertain by 1.6x between two runs, and every "faster than ZipNN
on float32 / deltas" statement is withdrawn until that is explained. What holds in both runs: ours smaller on every
row except the bfloat16 single file in the fast profile (ZipNN 0.008 points smaller); ZipNN at least as fast as ours
to decode float32 at one thread; ours faster on 16-bit single files.
