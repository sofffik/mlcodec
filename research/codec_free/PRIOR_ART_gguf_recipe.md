# Prior art for "store the recipe, not the quantised file" (searched 2026-12-03, AFTER the work - should have been before)

Checked by reading the pages themselves on 2026-12-03 (not only a helper's summary).

## Published before us
1. **ggufpacker** (MIT, `pip install ggufpacker`), llama.cpp discussion 25354, 2026-07-06, author theadamdanielsson.
   https://github.com/ggml-org/llama.cpp/discussions/25354
   Stores the F16 once plus a recipe per quant file and a zstd correction delta; regenerates with an external
   `llama-quantize`. bartowski/Llama-3.2-1B-Instruct-GGUF: 16.0 GB -> 1.8 GB (8.7x), 17/17 quants sha256-identical in
   283 s; 40/40 files over two families (Llama-3.2-1B, Qwen2.5-1.5B). Stated limits: packs are machine/build-scoped,
   the F16 must be in the pack, bigger models not measured. Same author: PR 25353 (`-ffp-contract=off` on
   ggml-quants.c, open since 2026-07-06) - quantisation differs between x86/gcc and arm64/clang in 113/147 tensors,
   0.196 % of bytes, cause FMA contraction.
2. **arXiv 2610.19498** (2026-10-14), "What You Sign Is Not What You Run: The Verifiability Gap in Quantized LLM Supply
   Chains". 200 most-downloaded GGUF repos: 0/198 record the build environment. With the FP-contraction setting and the
   per-tensor recipe added, 7/8 Q4_K_M-class files re-derive bit for bit on x86 (5/8 arm64); a recomputed imatrix did
   not match (it must be shipped); an older release did not re-derive.
3. ZipLLM (arXiv 2505.06252) proposes "base model + quantisation configuration" for GGUF, does not build it
   (helper's reading, not re-read by me).

## So what is NOT new in mlcodec's GGUF repo mode
- the idea itself (quants are a function of the float source; keep a recipe and a patch);
- the cause "fused multiply-add differs by build" (published 2026-07-06);
- the size when the float file stays in the pack: their 8.7x (11.5 %) is the same order as our 8.7-10.4 % rows.

## What differs (ours measured in STATUS.md; not claimed new until searched specifically)
- no uploader binary and no known build: the quantiser is ported and the build's fused sites are found per tensor
  by search (three builds so far), so one container restores on any machine; ggufpacker is build-scoped by its own
  statement, the paper needs the flag disclosed;
- the float source is named OUTSIDE the container (upstream safetensors), 0.03-0.15 % instead of ~10 %;
- importance-matrix codebook types (IQ1-IQ3) of mradermacher i1 repos, 2024 and 2026 builds, 882 files exact;
  causes beyond FMA (uint8 levels, F16 read, unrounded scale, sort ties);
- speed: NOT weaker (corrected 2026-12-03, measured): ggufpacker calls llama-quantize; ggml's own routine and the port
  run at the same speed a thread on the same real blocks (port 0.64-1.96 x ggml over the seven codebook types, median
  about 1.0; PREDICTION_imxlaw.md). My first line here compared our codebook-heavy i1 repositories (7-18 MB/s on 4
  cores) with its K-type bartowski repository - different files.
- weaker than theirs: unsloth 98-99.98 % of blocks, only 0.5-1.7 B models measured.

## Public size numbers (Hugging Face blog, read 2026-12-03)
- "over 3.5PB of .gguf files, most of which are quantized versions of other models on the Hub" (2025-02-12,
  blog/from-chunks-to-blocks); Xet chunk dedup on one 29-quant repo: 191 GB -> about 97 GB.
- mradermacher 6.1 PB / 42,000 repos, RichardErkhov 1.7 PB / 25,000 repos (2025-07-15, blog/migrating-the-hub-to-xet).
- list price of public storage $12 a TB a month (docs/hub/storage-limits; helper's reading).
- ESTIMATE, not a measurement: 8 PB x $12 x 12 = about $1.15 M a year at LIST price as an upper bound, one buyer
  (the Hub), who already halves it with Xet. Unknown: today's GGUF bytes, the share whose upstream and matrix exist.

## Risk
If PR 25353 is merged, new files become reproducible by anyone with the binary; the port + mask search then matters
only for the files that already exist.
