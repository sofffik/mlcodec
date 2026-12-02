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

## Outcomes so far (2026-12-02)
Integer coder on Linux (ints_linux_result.txt, AMD EPYC 9V74, the code of commit 3f7391a):
1. HELD: the hash of the coded bytes equals the Windows one (960afe58...): zig cc on Windows and the runner's compiler write the same bytes.
2. HELD: size equal to pcodec on the independent-draw tensors (19.62 / 39.24 / 74.92 / 25.01 / 3.13 % against 19.63 / 39.24 / 75.05 / 25.00 / 3.13 %); 6.5 % under pcodec on the smooth grid (17.61 against 18.84 %).
3. Speed, one thread: encode ours 130-766 MB/s against pcodec 104-1659 (ours faster on 3 of 7, slower on 4); DECODE ours 169-1437
   against pcodec 1098-12125: pcodec is 4.8-11x faster. lzma decodes slower than ours everywhere; zstd decodes faster than ours on
   every tensor except the position ids. By the rule written above, the integer path needs more decode speed before it is
   offered for large integer data.
   The "all threads" column equalled one thread: the arrays (4 M values) were below one piece (2^22 values). Fixed after
   this run: pieces of 2^20 values, four symbols a step when a block has no context, and values rebuilt straight into the
   output. Laptop, same table, decode MB/s one thread -> all threads: 533 -> 1672, 283 -> 885, 160 -> 429, 458 -> 1221,
   942 -> 2327, 1336 -> 3376, 275 -> 701 (pcodec, one thread, same laptop: 2026 / 1688 / 1178 / 3352 / 3453 / 4296 / 1630).
   Still open: one thread is 3-7x behind pcodec on the streams that carry raw bits per value.
Real Xet, first repository (xet_bge_result.txt): the build worked at the first attempt (prediction 4: I gave a failure 30 %).
bge-large 2.57 GB: emulation 80.62 % (identical to run 6), real Xet 81.43 % with shards: +0.81 points, inside prediction 3;
the real chunker produced exactly my chunk count (39,953) and unique count (39,878).
