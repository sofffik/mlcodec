# Performance notes (0.2.7)

> **0.2.7 note.** The `SHORT8` and `READ8` switches described below are withdrawn. `SHORT8` returned wrong
> values for block sizes that are not a multiple of 8, and on the servers it gave +1% (Xeon 8370C) and 0%
> (Neoverse-N2); the +8% recorded here came from a one-thread A/B on a busy laptop. The sections are kept as a
> record. Current numbers and what remains open are in `CHANGELOG.md` under 0.2.7.


These notes explain the one known speed gap and where the next safe improvement is.
They are engineering notes, not a public claim.

## The 16-bit single-decode gap

Round-12 numbers for `x_t16.bin` (70.368 M float16 values, 141 MB, no reference,
level 2 / `fast, 16-bit`):

| runner | fdl4 1 thread | ZipNN 1 thread | fdl4 4 threads | ZipNN 4 threads |
|---|---:|---:|---:|---:|
| decode MB/s | 3380 | 4498 | 8062 | 9667 |

This is about **0.59 ns/value for fdl4 vs 0.445 ns/value for ZipNN** at one thread.
The comparison already favours fdl4 slightly: ZipNN's timed `decompress()` allocates
its output buffer inside the call, while the fdl4 self-test times only `fdl4_decode`
after preallocating output and excludes the bitwise check.

The gap is **not** in the Python wrapper. The recorded benchmark runs the standalone
C self-test; no Python code, file I/O or output allocation is timed. In real use the
wrappers add no avoidable copy on decode:

- `mlcodec.decompress`: zero-copy input view, one necessary output allocation.
- `torch_ckpt.torch_load`: `f.read()` into bytes, zero-copy `np.frombuffer`, decode
  into a preallocated array. Coded payloads carry no separate BLAKE2b digest (a 64-bit checksum inside each fdl4
  block is verified); only raw payloads have a footer digest.
- `st._decode_tensors`: one avoidable copy of the compressed payload
  (`buf = np.empty(); f.readinto()`), worth fixing for many small tensors but not
  enough to explain a 1.8-cycles/value C gap.

## Likely C cause

In the 16-bit fast path, the coded byte is read from 8 interleaved bit
streams using only 4 independent 64-bit dependency chains. (Historical note; `read_codes` is not a function in the
current `src_c/`.) A table lookup has a
~4–5 cycle load-use latency, so 4 chains put a floor near 1.2–1.3 cycles/value.
Measured decode is ~1.8 cycles/value, leaving little room for the reconstruction
pass. ZipNN uses zstd Huffman decoding with 4X1/4X2 interleaving (4–8 states),
which hides more of that latency.

The final `wr16` merge (one high byte + one raw low byte -> one 16-bit store) is
vectorisable and estimated at 0.2–0.4 cycles/value, but is secondary.

Block/table setup, thread scheduling and size overhead are all under ~1–2% here.
Scaling from 1 to 4 threads is actually better for fdl4 (2.38x vs 2.15x), so the
problem is the single-thread baseline, not parallelism.

## Measured decoder changes

1. **Raise ILP from 4 to 8 states** using the existing 8 streams (`READ8`).
   Tested locally and rejected: the bitstream stayed identical but decode got slower
   (`benchmarks/results/decode-ab.json`). Withdrawn; `READ8` is not a switch in current `src_c/`.
2. **Verify/force vectorisation of the final 16-bit merge.** GCC 14 already vectorises
   the `wr16` reconstruction loop at `-O3` (16-byte and 8-byte vectors), so no source
   change was needed.
3. **Short-code fast path (`SHORT8`).** Accepted for single decode only. When all
   effective code lengths are <= 8, the 16-bit reader uses the existing 256-entry table
   with a simple bit extractor. Delta decode keeps the shipped path because A/B did
   not show a reliable gain there. Formal 1-thread A/B on 70 M float16 values
   (`benchmarks/results/short8-ab-single.json`, 7 launches x 20 reps, interleaved):
   identical `bytes`, `pct` and `code_hash`, every run `BIT-EXACT`; median decode
   2375 -> 2563 MB/s (0.842 -> 0.780 ns/value), best 2567 -> 2662 MB/s. Delta A/B
   (`short8-ab-delta.json`) also had identical code. The switch is decoder-only and
   does not change the encoder or bitstream. Withdrawn (0.2.7 note); `SHORT8` is not a switch in current `src_c/`.
4. **Trim decode-side scratch allocations** in `work()`. <2% on large single tensors,
   useful for checkpoints with hundreds of small tensors; low risk.
5. **Cache Huffman tables across blocks** when lengths repeat. <1%; low value.

Items that would require a format change: changing `NLF` from 8, changing `HMAXS`
above 11, changing canonical code construction, adding a new mode byte, changing
`BLK`, or changing the sign-magnitude mapping. The ranked fixes above do not touch
the bitstream.

## Verification protocol

A clean baseline now exists for the Python-level comparison:
`benchmarks/results/docker-zipnn.json` (Linux container, CPU torch, ZipNN 0.5.4,
all five synthetic cases bit-exact). It fixes the harness bug where ZipNN 0.5.4
mutated its input and poisoned later exactness checks. Use it as the reference
point before touching C.

For a C change, use `benchmarks/run_decode_ab.py` with two builds from identical
source. It alternates variants per
launch, reports min and median `dec_MBps` and ns/value, and requires identical
compressed bytes, percentage and `code_hash` plus `BIT-EXACT` on every run. Use
1-thread runs for the byte-identity check: blocks are placed in block order
(`src_c/fdl4.c`), so 4-thread `code_hash` does not vary; `SPEC.md` says the bytes do
not depend on the thread count. Compressed size and decode exactness remain stable.

First profile the 16-bit reader and the `wr16` merge for one block. (`PROF_T0` / `PROF_ADD` are empty macros in
`src_c/fdl4.c`, used nowhere.) That settles the ILP-vs-merge split before
rewriting the hot loop. Only after the 1-thread result is established should the
4-thread result be repeated.

### Local A/B result: eight states did not help

`benchmarks/run_decode_ab.py` ran the original `t16.bin` single / 16-bit case on
WSL2 x86_64 with gcc 14.2.0: 5 process launches per variant and thread count,
best of 20 reps per launch, alternating order. Full report:
`benchmarks/results/decode-ab.json`.

| `READ8` | 1-thread median / best MB/s | 4-thread median / best MB/s |
|---|---:|---:|
| 0 (shipped 4-state) | 2258 / 2527 | 2246 / 2342 |
| 1 (8-state x4) | 1320 / 1398 | 1354 / 1427 |
| 2 (8-state x2) | 2322 / 2497 | 2003 / 2367 |

Every launch was `BIT-EXACT` and every variant produced the same compressed byte
count, percentage and `code_hash` (`2b5f74d4fa59d1ce`), so the bitstream did not
change. `READ8=1` is a clear regression, consistent with register spills.
`READ8=2` is within noise at one thread and worse at four; it is **not** adopted.
The default is no `READ8` (not a switch in current `src_c/`). The next lower-risk C work is the final `wr16`
merge, not more interleaved states.

## Checkpoint-spacing evidence

`benchmarks/results/checkpoints-pt-multi.json` adds four local real `.pt`
checkpoints from two model families (v20c and v22_B), with spacings 1, 8, 1 and
5 epochs, 3 repetitions, one untimed warmup and a clean Linux container with
ZipNN 0.5.4. All file and optimizer rows were bit-exact. Delta size ratios were
75.6%, 82.5%, 81.0% and 83.5% for mlcodec, versus 91.9–92.6% for zstd level 3
and 82.8–83.4% for ZipNN byte mode. Generated Adam-like state from the same
models was 93.6–94.1% single and 71.5–71.8% delta.

This confirms the expected spacing trend but is not a public result: ZipNN is a
whole-file byte baseline rather than a tensor-aware delta codec, and local
encode timings were noisy. Ratios are the stable part of this run.

## Practical importance

For end-to-end checkpoint loading, I/O dominates: a 1.6 GB load took 2.31 s while
C decode was about 0.35 s at 4 threads. Closing the C gap helps standalone tensor
decode and high-bandwidth memory paths, but the larger product wins remain format,
integrations and reproducible benchmarks.
