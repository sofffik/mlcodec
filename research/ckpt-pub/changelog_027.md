## 0.2.7 — 2026-11-25

Review pass over 0.2.0–0.2.6, then fixes in the codec itself. The fdl4 stream gets format version 1;
version 0 streams and all wrapper files written by earlier versions stay readable.

### Fixed
- **Wrong data from the `SHORT8` decoder shortcut (0.2.5).** In turbo single mode it read the last
  values of a block from stream 0 instead of stream `i mod 8`, so a block whose size is not a multiple
  of 8 decoded to different values (first seen on a float16 tensor of 1,048,581 values). No test covered
  such sizes. On the servers the shortcut gave +1% (Intel Xeon 8370C) and 0% (Neoverse-N2), so it was
  removed rather than repaired; the rejected `READ8` experiment was removed with it.
- **Load speed lost to BLAKE2b digests (0.2.1).** On one 67 MB tensor: `decompress` 3854 MB/s,
  `load_state` 464 MB/s, `torch_load` 329 MB/s. Coded payloads and references are no longer hashed in
  Python (see the block checksum below). Raw (non-float) payloads keep their digest.
- **`torch.load` without `weights_only`** in the safetensors fallback of `integrations.py`.
- **`SPEC.md` said the thread count does not change the output bytes; it could.** Blocks were written
  in completion order. The encoder now places blocks in block order.
- A `.tobytes()` copy of every payload in `torch_save`; a `KeyError` for a tensor missing from the base
  model in `st.py` is now a `ValueError`.

### Added
- **Checked decoder.** `fdl4_decode2(W, ...)` takes the width the caller's buffer was sized for, checks
  everything it parses and where every stream ends, and returns an error code on bad input. It does not
  read outside the input or write outside the output. Bounds checks run once per stretch, not per value:
  each decoder works out how many groups every stream can serve at the longest code, decodes those
  unchecked, and repeats.
- **Block checksum, fdl4 format version 1.** The index entry grows from 12 to 20 bytes and carries a
  64-bit checksum of the block's decoded values (eight lanes of 64x64->128-bit multiply-fold, about
  18 GB/s on one laptop core). The decoder verifies it in its own threads. It catches damaged payloads
  and a delta reference with other values. `DecodeError` (a `ValueError`) reports both.
- **Stored blocks.** A block that would code to more than its raw size is stored as is (first byte 6):
  random bytes now come out at 100.00% instead of expanding.
- **Whole checkpoints in parallel.** A real checkpoint is hundreds of tensors smaller than one codec
  block, so block threads had nothing to share. `save_state`, `load_state`, `torch_save`, `torch_load`,
  `compress_file` and `decompress_file` now code tensors of at most one block one per pool thread (the
  C calls release the GIL) and larger tensors with the codec's block threads; payloads are written in
  order. Working memory is pooled inside the library and released by `mlcodec.trim()` (called
  automatically after every save and load).
- Self-test: a known-answer check of the checksum and a damaged-input mode
  (`fdl4 W target ref threads reps level trials`).
- Tests: every size from 1 to 40 and around 2^20 at every profile, width and mode; the coded bytes do
  not depend on the thread count; a reference with the right shape but other values is refused in all
  three formats; byte flips must raise or return exactly the original data.

### Changed
- Package version 0.2.6 → 0.2.7. `SPEC.md`, `README.md`, `PERFORMANCE.md` and `benchmarks/README.md`
  updated; the `SHORT8` / `READ8` sections are marked as withdrawn.
- New files no longer carry `digest` for coded payloads or `ref_digest`; readers verify them when an
  older file has them. A file without `ref_digest` is no longer an error.

### Verified (public GitHub runners, rounds 15, 16 and 18; reports in `benchmarks/results/server-0.2.7/`)
- Address + undefined-behaviour sanitizers, Linux x86-64 and aarch64: 21,800 damaged inputs per system
  in round 15 and 9,000 in round 16; no report, no silently wrong result, identical counts on both.
- Thread sanitizer: round 15 reported one race, the shared error flag written by several threads on
  damaged input; it is atomic now. Round 16: 12 runs (4 threads, 5 blocks, encode, decode, 150 damaged
  inputs each) on each Linux system, no report.
- The coded bytes of three generated cases have the same hash on Linux x86-64, Linux aarch64, macOS
  arm64, Windows x86-64 and the development laptop (clang 18, 20 and 21, Apple clang 21, zig), and at
  1 and 4 threads.
- `pip install .` from source and all six test files pass on the four systems (129 robustness checks
  with torch, 122 without).
- Cost of the checks against the unchecked round-12 source, one thread, decode MB/s: fp32 delta
  997 → 953 (EPYC 7763) and 1205 → 1131 (Neoverse-N2); fp32 single 2132 → 2006 and 1778 → 1637;
  16-bit turbo delta 921 → 839 and 921 → 779. Encode loses 2–5%.
- Against ZipNN 0.5.4, EPYC 7763, 4 threads, encode / decode MB/s, separate files per data set:
  fp32 delta 895 / 2054 vs 368 / 721; fp32 single 1600 / 4067 vs 754 / 4002; 16-bit turbo delta
  767 / 1838 vs 420 / 901; 16-bit turbo single 1041 / 4147 vs 2149 / 5842.
- Whole checkpoints through the module, ZipNN called once per tensor, EPYC 7763 (round 15) and Xeon
  8370C (round 18), 4 threads, in memory:
  - Pythia-70m (76 tensors), single 893 / 2070 vs 878 / 3202 (41.9% vs 42.2%); against the previous
    step 579 / 1009 vs 480 / 806 (30.3% vs 35.1%).
  - SmolLM2-360M-Instruct, bfloat16 (290 tensors), single 630 / 1737 vs 1863 / 4383 (66.6% vs 67.2%);
    against its base 334 / 797 vs 1210 / 1752 (45.2% vs 54.4%).
  - The same model at the turbo profile: single 627 / 2571 vs 1394 / 4472 (67.2% vs 67.2%); against
    its base 448 / 1408 vs 839 / 1341, but 57.8% vs 54.4%. Turbo is the wrong profile for a fine-tune
    against its base.
- Laptop, Sofi's world-model checkpoint (448 float32 tensors, 49.8 MB, every tensor smaller than one
  block), in memory, 12 threads: 205 / 436 MB/s before, 885 / 1636 after (single); 166 / 428 before,
  871 / 1959 after (against the previous epoch).

### Known gaps
- 16-bit models: ZipNN is 2.2–3.6x faster through the module on bfloat16 data; mlcodec is 1–17%
  smaller. Not closed.
- The checksum does not authenticate a file. Do not treat it as protection against deliberate tampering.
- The streaming container (`FDL4STRM`) still hashes with BLAKE2b in Python and codes one block at a
  time on one thread.
- One local run of the damaged-input test printed no result line; 60 repeats and all sanitizer runs
  were clean. Unexplained.
- Nothing was measured on more than 4 server threads, on a GPU, or with real FSDP / DeepSpeed.

### Not changed
- `FDLS0001`, `FDLT0001`, `FDLT2CKP` and `FDL4STRM` wrapper layouts; the three profiles' block coding.

