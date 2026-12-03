# How many popular GGUF files can be checked against the weights they claim to come from?

Sofia Budman, 2026-12-03. Measured with the mlcodec package (exact re-quantisation of llama.cpp's quantisers).

## Question
A GGUF file on Hugging Face says, in its model card, which float model it was quantised from. Can anyone check
that claim, using only the published float weights and the published files? The build that made the file (compiler,
CPU, llama.cpp version) is not recorded anywhere, and quantisation is not bit-reproducible across builds.

## Method
- Sample: the 200 most-downloaded GGUF repositories on the Hub, as listed by its API on 2026-12-03
  (10.2 M to 0.43 M downloads; 168 created in 2026). Per repository one K-type file (Q4_K_M first) and one
  codebook-type file (IQ2/IQ3) when present: 264 files.
- Reference: the float safetensors of the base model named on the card, followed up to three steps.
- Per file up to 8 quantised tensors; whole rows from the middle of each (about 262,000 weights), fetched by HTTP
  range requests from both repositories. No file was downloaded whole: 6.5 GB in total, 8 minutes on 8 free CI runners.
- Each block re-derived from the float weights alone, under every build class the package knows (fused-multiply-add
  sites found by search, fp16 reading, the importance matrix when the repository ships one). Nothing is taken from
  the file except the tensor type. A block counts as exact only if every byte matches.
- Controls: two repositories already rebuilt byte-for-byte as whole files came out exact on every sampled block; the
  same file checked against the wrong float model (the base instead of the coder variant) paired no tensor.

## Result
Float reference found for 160 of 200 repositories (80 %). Of the 198 files whose tensors paired with it:

| outcome on the sample | files | share |
|---|---|---|
| every sampled block exact, one build, every chosen tensor paired | 33 | 17 % |
| every block of the paired tensors exact, some tensors not paired | 37 | 19 % |
| 99.9 % or more | 3 | 2 % |
| 90-99.9 % (median 98.4 %) | 36 | 18 % |
| under 90 % | 89 | 45 % |

Why files do not check out:
- **39 files were made with an importance matrix that the repository does not publish** (the file's header names
  one). Without it the search cannot be repeated: these files cannot be checked by anyone. Only 35 of the 200
  repositories publish their matrix.
- Of the 94 files whose header names no matrix, 51 (54 %) were exact on the tensors that paired.
- The largest uploader in the sample (60 files) ships its matrix: 6 files exact, 23 between 90 and 99.9 % of
  blocks, 22 under 90 %. The cause of its misses is open (below).
- 33 files with no matrix named do not derive; not measured why (other weights than the card names, another tool,
  a quantiser version not covered).
- Of the 70 exact files, 66 needed no fused arithmetic: this year's files are mostly from unfused builds.

Two side counts from the same files: none of the 264 had bytes after its last tensor (the hiding place used by the
malicious GGUF files reported in November 2026), and 93 of the 178 files that carry a chat template differ from
the base model's own template, so a template difference by itself means little.

## What it means
- Today, **about one popular GGUF file in six can be shown to be an exact derivation of its claimed weights**, and
  about one in three on the tensors that pair. The method is not the main limit: unpublished importance matrices are.
  Publishing the matrix file next to the quants would make most of the remaining files checkable.
- A sample can show that a file is not an exact derivation; it cannot prove that it is. "Exact on the sample" means
  a candidate for a full check. No file here is called tampered: a file that does not derive was, far more likely,
  made from other weights or by another tool.

## What the misses are, where the matrix is published
The largest uploader's misses were taken apart (fixtures and a second census pass):
- Its tensors quantised WITHOUT the matrix are 100 % exact (31 of 31 sampled), so the float weights and the build are
  right; only the matrix-weighted path differs.
- The missed blocks are near-ties: re-quantising with the float or the matrix changed by 1e-6 to 3e-6 (relative)
  reproduces the file's exact bytes for 3 in 4 of them, while 0 of 725 deliberately corrupted blocks pass the same
  test. Which last-bit difference in that uploader's matrix path decides the ties is not found: a different matrix
  run in the header, the legacy matrix format, the summation order, and a constant factor on the matrix were each
  tested and rejected.
- In honest files of the other uploaders the same test explains every remaining missed block (2 of 32,756 in Q4_K,
  3 of 32,756 in Q5_K) and 97 % of the misses of a static Q3_K file.
- Counting such tie blocks as derived moves 9 files from 90-99.9 % to 99.9 % or more; the headline stays 17 %.

Data: `census_repos.json` (the sample), `census_results/*.jsonl` (one record per repository and file),
`census_summary.py`; job: `census_job.py`, `derive_exact.py`; predictions and controls: `PREDICTION_census.md`.
