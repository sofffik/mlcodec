# Free-runner jobs for the mlcodec weak points (written 2026-12-02, before the runs)

## Real Xet next to our emulation (mode xet, 11 jobs = the 11 repositories of GGUF run 6)
The real code: huggingface/xet-core at commit eb7e66f2, its `xtool file upload` with a `local://` endpoint (no Hub, no
token), one file at a time. Bytes counted: xorb files + shard files. Our emulation: gear chunks with Xet's table,
identical chunks stored once across the repository's files, each chunk the smaller of LZ4 / byte-grouped LZ4 / raw.
Predictions:
1. All 11 repositories together: real within 3 points of the emulation (emulation in run 6: 81.02 %).
2. Per repository: within 3 points on 9 of 11; the two where chunk dedup dominates (unsloth 47.5 %, turintech 67.5 %)
   may differ by up to 6 points, because the real chunker's boundaries and its per-xorb compression choice differ from mine.
3. Sign: real slightly ABOVE the emulation (footers, shard files, compression chosen per xorb from a sample rather than
   the best per chunk): +0.2..+2 points.
4. The build of `xtool` may fail at the first attempt (the recipe was written from source without compiling): 30 %.
Decision: if 1 holds, the "against Xet" line of the results is quoted as measured with the real code; if the real
number is more than 3 points BELOW the emulation, every earlier "vs Xet" claim is restated with the real number.

## Integer coder on a Linux server (mode ints)
1. The hash of the coded bytes of the fixed set equals the Windows laptop's
   (960afe589712faa910981319dbcd21affefe10cb682daf53c350a3ba622d3c7e): the format's "same bytes everywhere" claim.
2. Size: ours = pcodec within 0.3 % on the independent-draw tensors; ours 3-10 % under pcodec on the smooth grid.
3. Speed, one thread: ours 0.7-1.0x of the laptop figures; pcodec decodes 3-10x faster than ours and encodes 1-3x faster;
   lzma decodes slower than ours on every tensor; zstd decodes several times faster than ours.
Decision: if pcodec is more than 5x faster to decode, the integer path gets a fast profile (bit-length classes without
contexts, prefix codes) before it is offered for large integer data; for checkpoint tensors (a small share of a
checkpoint) the present speed is not a bar.

## GGUF run 7 on free runners (mode gguf7; predictions in research/ckpt-pub/fork/t4job/PREDICTION_gguf7.md)
Unchanged predictions; the machine differs from run 6 (4 cores instead of 8), so speeds are compared v4 against v5 on
the same machine only.

## Where GGUF unpack time goes (mode gprof; written before the run)
Real files (Qwen2.5-0.5B-Instruct-GGUF: fp16 + q8_0 + q6_k + q4_k_m + q3_k_m), unpack under the Python profiler.
Prediction: the C call that repeats llama.cpp's scale search takes 60-80 % of the unpack time; numpy / Python work
around it (code prediction, packing, interleaving) 15-30 %; zstd and sha256 under 10 %.
Decision: Python share above 40 % -> move that part to C first (no size cost). Search share above 80 % -> only a
"law stored" fast profile can make unpack fast, at +3..7 points of size.

## Outcome of the unpack profile, and the second run (written 2026-12-02 before the second run)
First run (run 46912460446, Xeon 6975P-C, 4 cores): unpack 20.0 s = 176 MB/s, every file exact. My prediction FAILED: the
scale search (lawpred) is 5.5 s = 27 %, not 60-80 %. Decode of the codes 4.1 s; numpy conversions 2.5 s; sha256 2.2 s on one
thread; file reads 1.5 s; and a new thread pool per call: 2618 pools, 9514 threads. So about half is wrapper, and by the rule
above that part goes first.
Second run, same files, after the four changes (shared pool, unfolding in C, threaded F16 conversion, parallel hashing):
prediction 13-15 s (1.35-1.55x), every file exact, pack time unchanged or slightly better.

## Second profile run: outcome, and a same-machine A/B (written 2026-12-02 before the A/B)
Run 46915999083 (AMD EPYC 7763, a slower CPU than the first run's Xeon 6975P-C): unpack 17.1 s = 205 MB/s, every file exact.
My prediction (13-15 s) FAILED as stated: 20.0 -> 17.1 s is 1.17x. But the two runs were on different CPUs: pack, which
the change barely touches, took 31.0 s on the first and 36.7 s on the second. So neither the 1.17x nor a rescaled
1.38x is a measurement of the gain. In the profile the wrapper is mostly gone: the two C calls (scale search 5.9 s, code
decode 3.5 s) are now 53 % of the time; hashing fell from 2.2 s to 0.7 s; the 2618 thread pools are gone.
A/B on one machine (unpack_ab2.py): the old and the new module unpack the same container, interleaved, 4 times each.
Prediction: 1.25-1.45x, containers byte-identical, every file exact.
Integer coder, second Linux run (same CPU model as the first, EPYC 9V74), decode MB/s one thread, before -> after the two
decode changes: 591 -> 766, 328 -> 429, 169 -> 227, 461 -> 569, 1103 -> 1588, 1437 -> 1676, 237 -> 282, 193 -> 338;
all threads 2243 / 1216 / 639 / 1464 / 3400 / 4417 / 788 / 805. pcodec, one thread: 4134 / 2393 / 1263 / 5677 / 5765 /
12502 / 1768: still 3.6-10x ahead of our one thread, 1.7-3.9x ahead of our four threads. Encode with four threads is
ahead of pcodec on 5 of 7. The hash of the coded bytes changed to 632fb55d... on BOTH Linux and Windows (the piece size
is written in the frame header and went from 2^22 to 2^20): byte identity across the two systems still holds.

## Outcome of the same-machine A/B (run 46926442826, Xeon 6975P-C, 4 cores, Qwen2.5-0.5B-Instruct 5 files, 3.52 GB)
Old module 20.2 / 20.2 / 20.3 / 20.6 s = 174 MB/s; new module 13.7 / 13.9 / 13.9 / 13.9 s = 258 MB/s: 1.48x, a hair above my
1.25-1.45x. The two containers are byte-identical and every file is rebuilt exactly by both. On this CPU the first
prediction (13-15 s) is met: the 17.1 s of the second profile run was the slower machine.
Next lever, from the second profile: the two C calls (scale search, code decode) are now more than half of the time.
