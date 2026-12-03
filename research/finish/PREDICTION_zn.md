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
