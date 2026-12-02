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
