# mlcodec - status, 2026-12-03

One page: what the code does, what was measured, what each number means, what is closed and what is open.
Every number is labelled **measured** (a real run, bit-exact round trip checked), **computed** (entropy or
arithmetic on real data, no coder built) or **not built**. Raw outputs live under `research/` (path given per row).

Copyright Sofia Budman. Private, not published. Format not frozen. Talk to a patent attorney before any publication.

## 1. What it does

`mlcodec` is a lossless coder for machine-learning tensors: C libraries (`src_c/fdl4.c`, `fdl4_tpl.h`,
`fdli.c`, `ggufq.c`, `replay.c`) and a Python package (`mlcodec/`). Every decode is bit-for-bit identical to the input.

| Feature | Where | State |
|---|---|---|
| Single tensors fp32 / fp16 / bf16, three profiles: `0` fast, `1` compact (rANS), `2` = `0` without block modes 11-12 (smaller and slower to decode on light fine-tunes, see section 3), `auto:<storage MB/s>` | `mlcodec/__init__.py`, `src_c/fdl4.c` | working, tested |
| Delta against a reference tensor (previous checkpoint, base model) | same | working, tested |
| Whole files: safetensors <-> `.fdlt`, full PyTorch checkpoints, raw files larger than RAM (`FDL4STRM`), random access per tensor | `mlcodec/` , CLI `python -m mlcodec` | working, tested |
| Framework hooks: Lightning, HF Trainer, FSDP full state, torch DCP resharding, DeepSpeed ZeRO consolidation | `mlcodec/hooks.py`, `integrations.py` | working on CPU/gloo; GPU/NCCL not validated |
| Reference kept on disk (`ref_dir`): RAM held for the reference 1.18x -> 0.02x of a checkpoint | `mlcodec/` | working |
| Reference kept CODED (`ref_coded=True`), in memory or in one coded scratch file; each tensor decoded only when the next save needs it | `mlcodec/torch_ckpt.py` | working, tested |
| Whole-number front end: float data that is really `reference + n * step`, found from the values alone (`mlcodec.rules`) | `mlcodec/rules.py` | working, tested, measured on real ERA5 |
| GGUF repo mode: every quant of a model against one reference file, the block law stored as a difference from llama.cpp's own search | `mlcodec/gguf_repo.py`, `src_c/ggufq.c` | working; `research/gguf/run3_11repos_results.txt` (11-repo run) |
| Exact per-step checkpoints: C replay of the optimizer step + stored correction (`mlcodec.replay`) | `src_c/replay.c`, `mlcodec/replay/`, [standalone package](replay/README.md) | C replay verified on 4 platforms, standalone tested on Linux x86-64 |
| Many model versions on one GPU, bit-exact switch with a Triton kernel (`mlcodec.versions`) | `mlcodec/versions.py` | working on T4 / L4 |
| Paper draft | `paper/mlcodec.tex` | draft |

Builds: clang (fastest decoder), gcc, zig on Windows (`build_lib.py`). Platforms run: Linux x86-64, Linux ARM64,
macOS ARM64, Windows x86-64.

## 2. Tests, as of today

| Run | Result |
|---|---|
| Laptop (Windows, zig build), 2026-12-01, all test files in `tests/` | **all 19 test files in `tests/`; all pass** (the two GGUF files print SKIP without the optional `gguf` package; `gguf` is not a declared dependency and is only needed to build the test fixtures). Before today the suite was red: `test_gguf_repo.py` failed instead of skipping, while this line still said 12 / 12. |
| Four platforms (GitHub runners, fork runs 45909911058 and 45910469789) | 44 / 44 test-file runs exit 0; replay digest identical on all four |
| GPU, Colab T4, 2026-12-01 (`research/ckpt-pub/fork/t4job/out_whole`) | `test_versions.py` 9 / 9 incl. kernel == CPU fallback for a whole foreign version |
| Every benchmark row below | round trip checked bit-exact inside the benchmark script |

## 3. Results

### Works (measured)

| What | Ours | Best other | Meaning | Source |
|---|---|---|---|---|
| bf16 safetensors, single file (8 files, 0.7-3.1 GB) | 65.1-66.4 % of raw | ZipNN 65.5-66.6 %; HF Xet BG4-LZ4 84.5-86.8 %; zstd -19 74.6-76.3 % | level with the best single-file coder, 20 points under what HF uses today | round 58b |
| fp32 checkpoint against the previous one (OLMo-2 7B) | 76.9 % | ZipNN 79.2 % | 2.3 points smaller; 2x faster encode, 1.8x faster decode | round 12 |
| fp32 single file, no reference (same model) | 83.15 % (compact 83.01 %) | ZipNN 83.16 % | a tie in size; 2.6x faster encode, 1.5x faster decode. This row was labelled 76.9 vs 79.2 until 2026-12-02: those are the row above | round 12 |
| Speed, 4 threads, fp32 change (enc / dec MB/s) | 1699 / 3480 | ZipNN 608 / 1228 | 2.8x | round 12 |
| Speed, 16-bit single decode, 4 threads | 8062 MB/s | ZipNN 9667 | **the one speed loss** (x0.83) | round 12 |
| Consecutive checkpoints of one training run (ULPack's Table 2, 6 rows) | 0.5504 / 0.5126 / 0.3221 / 0.4095 / 0.7820 / 0.5994 | ULPack's paper 0.5705 / 0.5267 / 0.3255 / 0.4167 / 0.7920 / 0.6012; **ULPack, our reimplementation, on the same runners** 0.5683 / 0.5245 / 0.3236 / 0.4147 / 0.7904 / 0.5985 (it lands 0.0016-0.0027 under the paper's own sizes); FM-Delta measured 0.6129 / 0.5679 / 0.3677 / 0.4660 / 0.8116 / 0.6412 | smaller than the paper's ULPack on all 6 rows; smaller than the reimplementation on 5 (larger on Pythia-70m by 0.09 points). One thread, same runner: our compact decodes 2.6-3.1x the reimplementation's speed (126-258 MB/s) and 5-11x FM-Delta's (42-66 MB/s). Speed against ULPack's published figures (other machine): compact 5.9x encode / 8.7x decode | round 43; `research/finish/PREDICTION_ulpack.md`, `PREDICTION_fmdelta.md` |
| Fine-tune against its base (bf16) | 44.9-45.8 % | ZipNN 54.4-54.9 % | ~10 points smaller | round 9 (`research/ckpt-pub/results/r9_result-ubuntu-latest.txt`) |
| Exact per-step checkpoint (replay + correction) | **1.08-1.16 B/param per step** (fp32 AdamW state = 12 B): gradient 1.08-1.16 + correction below 0.0003, 100 % of values restored bit for bit. Shipped `mlcodec.replay` on the ten stored GPU captures: Pythia-160m on an A100 and on a T4 (torch 2.14.1), a 35.8M model on a T4 under torch 2.5.1 and 2.14.1; the captures are samples of every 16th / 64th value | plain delta of the same states 6.3-7.2 B | 5.5-6.6x below a delta; replay not found published as bit-exact (TierCheck states theirs is not). Earlier figures: 1.31 was the first prototype, which replayed with torch's own CPU optimizer; 1.017 was the C replay on a laptop capture that was not kept. Neither has a raw file | `research/finish/results/replay_shipped_results.txt` |
| Versions on one card (L4) | switch 7.9-9.7 ms vs 58.7 ms full upload (`research/ckpt-pub/colab/kernel_results.txt`); whole foreign version 36.7 ms vs 252.6 ms (T4) | - | switching 6-7x faster; **serving throughput only 1.07-1.25x** | `fork/t4job/out_whole` |
| Size of one more version held next to its base (exact ladder of fixed-width streams) | 15 real fine-tunes that are related to their base in bits take 12.5-78.6 % of a full 16-bit copy, median 27.4 %: light fine-tunes 15.6-27.4 % (3.6-6.4x smaller), Instruct-type 58.2-58.7 % (1.7x), a copy under another name 12.5 % (the ladder's floor). Four more (Coder, Math, Sailor2) share nothing with the base in bits and cost a full copy; over all 19 the median is 47.0 %. On real cards: 12 versions on a T4 0-100 %, median 32.3 %; with the Triton kernel on an L4 (sizes with block offsets) 12.6 / 26.0 / 58.4 % for a light, a medium and an Instruct fine-tune of SmolLM2-360M; Qwen2.5-7B: six fine-tunes 6.2-100 %, median 48.3 % (CPU), on an L4 40.9 % (Instruct) and 61.1 % (Instruct-1M) | a full copy | Sofi's "versions should be 4x smaller": right for light fine-tunes (3.6-6.4x), not for Instruct-type ones (1.7x). Until 2026-12-03 three documents gave three forms of this (12.6-58.4 %; 12.5-78.6 % median ~32 %; 3.6-6.4x / 1.7x / 40.9 %): each was a different subset of the same raw files | `research/finish/results/versions_sizes.txt` (parsed from rounds 47 and 49 and `research/ckpt-pub/colab/card*.txt`, `kernel_results.txt`) |
| Fast profile on light fine-tunes (block modes 11, 12: unchanged values marked, small steps as bytes) | of raw, fast with / without them / compact: lr1e-5 fine-tune 0.0936 / 0.0701 / 0.0626; NuExtract-1.5-tiny 0.1163 / 0.0857 / 0.0786. One-thread decode 893 against 349 MB/s and 756 against 338; three heavier fine-tunes: same files | version 0.2.9 fast 0.0666 on the first model, at the compact coder's speed | **a decode-speed trade, not a size gain**: +2.4-3.1 points of raw for 2.2-2.6x decode and 2.1-2.3x encode; the larger file loads sooner from storage faster than 13-34 MB/s. A tolerance of 3-25 % was measured: it only switches the trade off. Size first: `compact`; by storage speed: `auto`; fast without these modes: profile `2` | `research/finish/results/m1112_result.txt` |
| Lossy checkpoint for resume (Pythia-70m) | no m + v 4 bits + w 16 bits = 2.4x smaller, costs ~5 training steps | - | works at small scale only | g1 |
| Compact-state training (Triton kernel, bf16 w + stochastic rounding, bf16 m, row x column v) | 4 B/param persistent instead of 12; GPU peak 26.4 -> 9.5 GB (Pythia-1B); ~5 of 800 steps lost (160m) | 8/4-bit Adam already shipped (torchao, Unsloth) | works; neighbouring products exist | fork 2 |
| Weight-decay low-half dictionary (fine-tuned weights alone) | 70.75 % | ZipNN 72.84 % | small, not found published | wrapper kind 4 |
| Tied tensors in a checkpoint stored once | a bf16 8192x256 tied pair: 2.78 MB (these lines named a 2048x256 pair until 2026-12-03; that pair writes 0.695 MB) | two coded copies 5.56 MB | tied weights cost one copy; the test is memory identity, so it is free and exact | 747e264 |
| Integer coder of our own (`mlcodec.ints`, `src_c/fdli.c`), 2026-12-02 | checkpoint tensors, of raw: int64 token ids 19.6 %, int32 ids 39.2 %, uint16 ids 74.9 %, int32 indices 25.0 %, 0/1 mask 3.1 %, position ids 0.00 %, a boolean triangle 0.05 %; one-byte types are coded too. Whole numbers of ARCO-ERA5 surface fields, through `mlcodec.rules`: 8.59 / 7.61 / 5.89 / 4.28 bits a value | lzma on the same tensors 22.4 / 44.4 / 81.3 / 26.2 / 3.7 / 3.1 / 0.07 %; the float path it replaces 32.4 / 64.0 / 82.9 / 50.5 / 15.8 %. ERA5: the package before 11.38 / 10.56 / 9.86 / 6.23; the study's median predictor + pcodec 8.82 / 7.99 / 6.23 / 5.07 | measured on the laptop (Windows, zig cc), one machine; 4 M synthetic values per tensor and 4 real fields + 3 of a second period. Speed 50-100 M values/s decode, 10-25 M values/s encode on one core: slow for one-byte data (69-105 MB/s). Real token-id text, where lzma finds repeats, is NOT measured | `tests/test_ints.py`, `research/intcoder/` |
| Integer coder on REAL token-id streams (copy mode, 2026-12-02 evening) | 3 M tokens each, bits a token, free 4-core Linux runner: GPT-2 code 2.74, GPT-2 docs 3.69, Qwen2.5 code 5.09, Qwen2.5 docs 4.02. lzma -6: 2.74 / 3.66 / 4.85 / 3.95 (we are 0 / +0.8 / +4.9 / +1.8 % behind); xz -9e 2.62 / 3.60 / 4.81 / 3.91; zstd -19 2.99 / 4.08 / 5.46 / 4.43 (we win all four); pcodec 7.61-11.14; the plain coder without copy mode 9.41-11.82. Exact. Encode 11-12 MB/s, decode 486-626 MB/s (lzma decode 217-328, zstd 1494-1952) | the first copy mode (greedy parse) gave 3.31 / 4.31 / 6.07 / 4.62: three causes were measured and repaired - pieces of 2^20 values cut the repeats, literals cost 12.5 bits against an entropy of 10.3 (the token rule assumes small values are frequent: now values are renumbered by frequency), and the greedy parse (now optimal by price). Still behind xz -9e by 2-6 %; encode is 20x slower than on tensors without repeats; decode is half of the first copy mode's 1146-1427 MB/s (one piece of 2^22 values does not split across threads) | `research/codec_free/tok_result_3_optimal_parse_long_window_ranks.txt`, `tests/test_ints.py` |

### GGUF repo mode (`mlcodec.gguf_repo`) - measured 2026-12-01, Colab, Python code

Every file rebuilt byte-identical (sha256), 33 / 33 rebuilds. Xet BG4-LZ4 on GGUF: 99.0-99.9 % of raw (round 58b,
measured on other GGUF files, not these).

| Repo | Files | Stored, % of the repo | Biggest remaining costs | Speed (pack / rebuild) |
|---|---|---|---|---|
| Qwen/Qwen2.5-0.5B-Instruct-GGUF (official) | 9, 5.37 GB | **18.6 %** (F16 reference 66.2 % of itself; quants 0.98-8.2 % of their size) | the F16 itself; law bytes of Q5_1 / IQ4_NL | 17 / 19 MB/s |
| same, F16 left out (Q8_0 is the reference) | 8, 4.11 GB | **17.5 %** of those 8 (Q8_0 74.5 %, others 1.2-12.3 %) | the Q8_0 reference | 13 / 15 MB/s |
| bartowski/Llama-3.2-1B-Instruct-GGUF | 18, 17.16 GB | **29.3 %** (F16 84.4 %; K-quants 0-7.3 %; IQ4_XS 4.4 %) | Q4_0_4_4 / 4_8 / 8_8 (types 31-33, now handled by the parser); F16 reference | 10 / 19 MB/s |

Without those two gaps the bartowski repo would be ~17-18 % (computed by subtracting their bytes, not run).
Hub survey (metadata, top 300 GGUF repos = 66.7 TB): an F16/BF16 file exists for 88.5 % of the bytes, 49 % are split
repos (handled: the reference is every shard), a named llama.cpp release only 12.9 % (`research/gguf/`).

### GGUF repo mode with references OUTSIDE the repository - measured 2026-12-02, free 4-core Linux runners
Every number below is a real Hub repository packed and rebuilt; every rebuild was checked file by file with sha256.
A reference is NAMED in the container (file name, size, sha256) and not stored: the reader supplies it.

| What | Result | Evidence |
|---|---|---|
| **The model's ORIGINAL safetensors weights as the reference** (`pack(..., external=[*.safetensors])`). A float GGUF file is a cast of them; tensors are paired by element count and a measured sample, since the two formats name them differently; a row order the converter changed (attention q / k of llama-architecture models) is found from the data and stored | **The eleven benchmark repositories, 109.0 GB: real Xet 81.27 % of raw, ours before 41.55 %, ours with the upstream weights named 22.06 %** (24.32 % in the first run, where OmniVoice was skipped by a job defect; OmniVoice re-run on the final code: 38.80 -> 0.38 %)**.** Per repository: Qwen3-ASR 18.80 -> 0.64 %, bge-large 22.04 -> 0.13 %, MiniCPM5-2B 46.10 -> 0.29 %, unsloth Qwen3.5-0.8B 12.14 -> 4.11 %, Sharp-Spark (no float file) 43.18 -> 4.73 %, gemma-E2B Artemis 47.39 -> 21.79 %, Qwen's own Qwen2.5-1.5B 22.71 -> 15.99 %, ccore 62.99 -> 56.49 %, Ternary-Bonsai 66.22 -> 61.50 %, HauhauCS 95.29 -> 78.83 %; two more: bartowski Qwen2.5-0.5B 9.82 -> 1.32 %, bartowski SmolLM2 10.76 -> 1.30 %. 13 of 13 rebuilt exact; three of them re-run on the final code (container version 7) with the same sizes | `research/codec_free/PREDICTION_stref.md`, `stref_results/SUMMARY.txt` |
| What is left in the 22.1 % | 24.1 GB: Ternary 7.9 (fork quant types), HauhauCS 6.2 (its card names the wrong base; 0.5 with the right file, next row), ccore 4.4 (a fine-tune whose own float weights are not published), Artemis 2.3, Qwen2.5-1.5B 2.1 (Qwen's own GGUF holds other weights than the published safetensors) | same |
| **A file of another GGUF repository as the reference** (`external=[file.gguf]`, `rank_external`) | HauhauCS Q4_K_M 7.38 GB (alone 96.82 %): 7.16 % with a sibling fine-tune's float file, 6.53 % with a K-type quant of the QAT base (new code), 19.14 % with Google's Q4_0, 72-74 % with the plain base its card names | `research/codec_free/PREDICTION_xext.md`, `PREDICTION_lawopt.md` |
| **Finding the reference automatically** (Hub model tree + name search, scored by range requests of about 20 MB a candidate - no download) | First pass, 14 repositories with no float file: a reference with score >= 0.9 for 10, two 0.5-1.2 TB repositories among them. Measured: mradermacher i1-Q6_K 99.86 -> 6.88 %, Google QAT Q4_0 94.79 -> 0.06 %, Sharp-Spark Q6_K_XL 98.76 -> 9.30 %. It did NOT find the right file for HauhauCS (two steps down the model tree); second pass running | `research/codec_free/PREDICTION_xscore.md`, `xscore_results/` |
| **Rebuild speed, and `laws="fast"`** | The K-type law was predicted by re-running the quantiser's scale search on rebuild: 11-21 MB/s on real files. Now: the search once a block, residuals through the integer coder; and `pack(laws="fast")` predicts the law from the search's starting point, so the rebuild runs no search. Real files: HauhauCS 6.53 % / rebuild 22 MB/s with `predict`, 7.31 % / 103 MB/s with `fast`; whole repository (25 files) 12.14 % / 117 MB/s and 12.33 % / 179 MB/s; pack 1.3-2.7x faster with `fast`. The default is `predict`; which should be the default is not decided | `research/codec_free/PREDICTION_lawopt.md`, `PREDICTION_cheaplaw.md` |
| Integrity found and repaired on the way | one damaged byte in a container's file table renamed a rebuilt file with no error -> the table is checksummed (container version 7, trailer `FDLGGUF2`; versions 5 and 6 still read, `tests/data/legacy`); a failed rebuild left half-written files -> removed on any failure; 300 of 300 damaged containers and 40 of 40 damaged references now leave nothing wrong behind | `tests/test_gguf_fuzz.py` |

Not measured: repositories above 26 GB a file (the 0.5-1.2 TB ones are scored, not packed); cross-repository
deduplication on the Hub itself, which Xet's 81 % does not include either. Prior art, two searches only: modelDNA
(arXiv 2607.10617) scores lineage across formats from weight samples and knows the q / k row permutation; ZipLLM (NSDI
2026) stores same-format fine-tunes as XOR against the base. Exact reconstruction of GGUF files from upstream weights
was not found in those searches (`research/codec_free/PRIOR_ART_external_refs_2026-12-02.md`).

### Exact re-quantisation of GGUF quants - measured 2026-12-03 (night), laptop fixtures and free 4-core Linux runners
A quantised tensor is a deterministic function of the float tensor, the importance matrix and the quantiser binary.
The packer runs ggml's own search again and stores only where the file differs. Every number is byte-identical
round trip; "blocks exact" = the whole 256-weight block re-computed bit for bit. Mathematics: `docs/MATH.md` 13.10-13.12;
predictions written before each run and their outcomes: `research/codec_free/PREDICTION_imxlaw.md`.

| What | Result | Evidence |
|---|---|---|
| **K types, IQ4, 32-weight types** made with an importance matrix: the law (and for Q4_0 / Q5_0 / Q4_1 / Q5_1 the codes) from ggml's matrix search | tensor through the container, % of itself: Q4_K 4.74 -> **0.04**, Q5_K 2.97 -> 0.03, Q6_K 7.99 -> 0.03, Q3_K 12.43 -> 0.06, IQ4_NL 9.26 -> 0.07, IQ4_XS 5.86 -> 0.49, Q4_0 6.33 -> 0.04, Q5_0 4.91 -> 0.03, Q5_1 7.43 -> 0.03, Q4_1 10.58 -> 0.04 | real tensors of mradermacher's i1 files vs the upstream float; **measured** |
| **All seven codebook types** (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S): the whole quantiser routine re-run, a patch list stored | **100.000 %** of 32 756 real blocks a type exact; tensor 10-23 % -> **0.01-0.02 %** of itself | `research/intcoder/cbx/`; **measured** |
| **IQ4_NL, IQ4_XS** as whole blocks (the codes rounded with the search's unrounded scale) | 0 of 262 080 and 0 of 32 756 real blocks missed, matrix-made and static files alike; IQ4_XS tensor 0.49 -> **0.01 %**, static 0.52 -> 0.01 %; 41-54 MB/s on 8 laptop threads | `research/intcoder/cbx/iq4check.py`; **measured** |
| What had to be copied before the bytes agreed | (1) which products the uploader's compiler fused (a 64-bit mask a tensor, found by search; three builds so far: mradermacher 2024, bartowski 2024, bartowski 2026 = none fused); (2) `make_qp_quants` keeps levels in unsigned bytes: -1 reads back as 255; (3) the quantiser read an F16 file: weights near 1e-8 are -0 there; (4) the quantiser's unrounded scale for the codes | each found by tracing missed blocks; **measured** |
| **Matrix files are GGUF files now**: both formats are read | 14 of 14 matrix files in 48 recently changed repositories (bartowski, unsloth, mradermacher) are GGUF format; a 2026-11 bartowski repository (another architecture's tensors, its own bf16 file): IQ2_S, IQ3_XXS, IQ3_S **0 of 32 760 blocks missed** | `imx_format_survey.py`; **measured** |
| **Whole repositories** with the upstream float and the repository's matrix named (not stored); % of raw, before tonight -> now | mradermacher i1, 24 files each: 8.57 GB **3.85 -> 0.04**; 19.27 GB **15.66 -> 0.04**; 20.12 GB **17.57 -> 0.03**. bartowski: 25.28 GB **4.98 -> 0.03**; 9.85 GB 1.32 -> 0.04; 6.48 GB 1.30 -> 0.04. unsloth 13.26 GB **4.35 -> 0.15** (its unexplained 1-2 % of blocks). Every file byte-identical (882 files over the night's twelve whole-repository runs). Step by step for the first: K types, IQ4 law, masks 1.29; 32-weight types 0.83; five codebook types 0.56; repacked tensors against the outside float 0.15; IQ1_S / IQ1_M 0.05; IQ4 whole blocks 0.04. What is left is headers and tokenizer tables | `research/codec_free/imx_results/`, predictions and outcomes in `PREDICTION_imxlaw.md`; **measured** |
| Nothing named outside (the repository's own float file is the reference) | bartowski Qwen2.5-1.5B 25.28 GB: 15.32 -> **10.36 %**, of which his f16 file is 10.34 points; a repository of 2026-11 (LFM3-1.7B, another architecture, GGUF-format matrix) 26.59 GB: 14.70 -> **8.66 %**, of which its bf16 file is 8.62 points - the quant files together are 0.03-0.04 points | the same; **measured** |
| The 13 benchmark repositories (109 GB), no matrix passed | with upstream weights named 22.06 -> **19.53 %**; without 41.10 -> 39.06 %; Xet 81.27 %. 20.5 of the 21.3 GB left sit in four repositories with no matching float | `stref_results3/`; **measured** |
| A third uploader (unsloth) with its matrix | 98.0-99.98 % of codebook blocks exact; the missing 1-2 % are NOT fused products (no mask helps); cause not found - the patch list absorbs it | `unsearch.py`, `undiag.py`; **measured** |
| **Speed** - the cost of exactness | the codebook quantiser runs again at packing and at rebuilding: 3-10 MB/s of those tensors on 8 laptop threads (older codebook coding: 14-24). Whole i1 repositories on 4 server cores: 8.57 GB pack 62 -> 20 MB/s, rebuild 137 -> 48 MB/s; 19.27 GB pack 12 -> 7, rebuild 31 -> 13; 20.12 GB pack 16 -> 10, rebuild 35 -> 18 (the "before" speeds are tonight's K-type build). `laws="fast"` keeps the fast path. Coefficient cache gave 1.1-1.4x, not the 3x expected | **measured** |

llama.cpp PR 25353 (read 2026-12-03): "make quantization bit-reproducible across compilers and architectures" - compiles
ggml-quants.c with -ffp-contract=off on GCC and Clang, on by default as proposed; opened 2026-07-06 by the ggufpacker
author, still OPEN, not merged, no reviews; MSVC not handled; a matrix-made file still needs its matrix. What it
changes for us: files from builds that take it are the unfused case our search already has (66 of the 70 exact
files in the census were unfused); every file made before it, and MSVC builds, still need the fused-site search;
and it would let a rebuild-and-compare tool (ggufpacker attest) work across machines for NEW files. Nothing to build.

Not done: the cause of unsloth's 1-2 %; a matrix file that is itself one of the packed files is stored twice (2.6 MB in a
26.6 GB repository); builds of
other compilers (Apple, MSVC) need their mask found once; a quantiser linked to another C library may order ties of
the IQ1 sort differently. Prior art, two searches: no published bit-exact rebuild of GGUF quants from float + matrix,
nor the fused-product mask, was found (`research/codec_free/PRIOR_ART_external_refs_2026-12-02.md`) - "not found",
not "new".

### Large, but not built (computed)

| What | Number | Meaning | Source |
|---|---|---|---|
| GGUF quants of one model against the repo's own F16 (bartowski Llama-3.2-1B, his llama.cpp b3821 + his imatrix) | Q8_0: 147/147 tensors byte-identical; Q6_K / Q4_K_M: 99.79 / 99.05 % of blocks identical -> ~0.3-1.1 % of the file to store | the two largest HF repos are GGUF quantiser repos (6.1 + 1.7 PB); keeping one file per model and rebuilding the rest is worth ~70-80 % of such a repo | round 63b |
| GGUF quant against the finest quant (no F16, no imatrix needed) | residual 0.08 bits/code (Q4_K), 0.19 (Q5_K), 0.35-0.39 (Q6_K); a smaller quant at 12.6-14.5 % of its size | robust fallback when the quantiser release is unknown | round 59b |
| Single GGUF file, any coder | floor 93-97 % of raw | not worth a mode of its own | round 59b |

### Closed (measured, with the reason)

| Direction | Result | Why it stops |
|---|---|---|
| Activations, lossless | ~1.5x on every tensor type, = LCT-style exponent coding | sign + 7 mantissa bits are noise against every neighbour; channel / token / previous-layer context buys 0.05-0.4 bits; layer difference is *worse* (1.40x vs 1.49x). Outputs of activation functions and norms are recomputed exactly (0 bits). (`fork/t4job/out_act2`) |
| Activations, "cheap fp8 prediction + exact correction" | computed 2-3x, not run | no buyer: training stack ~1.7 GB vs ~112 GB weights+Adam (7B); pipeline receivers have no weights; KV users accept lossy fp8 |
| KV cache, lossless | bf16 67 % (1.5x), fp16 85.7 % | same noise floor; lossy 4-bit KV (KIVI) gives 4x and is accepted (round 61b) |
| Tokenised training data | xz -9 24.8 % is the best generic; our float path 61 %; order-1 models *worse* than order-0 | only an LLM in the loop wins (ts_zip / LLMZip), a different product (round 62) |
| CPU+GPU placement for generation, real 7B, T4 | ours 1.7-2.0 tok/s vs llama.cpp F16 4.0-5.0, Q4_K_M 24 | llama.cpp computes offloaded layers on the CPU instead of moving them |
| Low-rank part + lossless residual for fine-tunes | no gain | round 57 |
| Optimizer state predicted by the optimizer rule, dense large pretraining (6.9B) | no gain | round f12; kept only for sparse / fine-tune state |
| Fused decode + matmul on GPU | faster than DFloat11 (6.8 vs 10.9 ms) | not new: NWC, MINE, Glyd are faster |

### Running

- Teacher-logit storage for distillation (Qwen2.5-1.5B -> 0.5B), Colab: `fork/t4job/distill_bench.py`,
  prediction in `PREDICTION_distill.md`. No result yet.

### Measured on branch `finish`, 2026-12-03 (free 4-core servers; every file or tensor restored and compared)

| What | Result | Source |
|---|---|---|
| ggufpacker 0.5.0 head to head, official llama-quantize of the uploader's release | Llama-3.2-1B (17.16 GB): ggufpacker 11.26 %; ours with the float file inside 12.21 % before block form 14, **9.72 %** with it; upstream safetensors named outside 0.03 %. Qwen2.5-1.5B (25.28 GB): 9.51 % / 10.36 % / **8.25 %** / 0.03 %. Pack time about equal, our rebuild 1.4-1.7x faster; every file of every tool sha256-identical | `research/finish/PREDICTION_ggufpacker.md`, `results/gp_llama_*` |
| Against ZipNN 0.5.4, every row on one machine (128 rows) | 1 WIN, 88 TRADE (ours smaller, slower), 7 LOSS: all on one bfloat16 single file, profiles fast / auto, where ZipNN is 0.008-0.012 points smaller (we decode 1.4-1.6x faster in memory). The gap is 77 KB on 988 MB: less than our per-block code-length tables (79 KB) plus stream index and checksums (21 KB). Deltas: ours 1-9.5 points smaller. Decode speed on float32 and deltas is NOT settled: ZipNN's per-tensor decode varied 1.6x between two runs on the same machine type while ours did not move; in one run ZipNN was 1.3-2.2x faster than our fast profile, in the other ours was 1.4x faster on the Pythia pair at four threads and ZipNN 1.1x faster at one. The older "faster than ZipNN on float32" records came from coding one whole-checkpoint buffer, which slows ZipNN by 1.4-1.6x (`research/finish/PREDICTION_zn.md`, post-mortem) | `research/finish/results/zn_result_job0.txt`, `zdiag_result.txt` |
| TensorDex (default settings), one hub per pair | hub growth 86-95 % of the fine-tune's file against ours 37-45 % (compact); its console's "1.35x" covers only the tensors it chose to recode. TensorDex's pulled file is not byte-identical to the original | `research/finish/PREDICTION_fmdelta.md`, `results/td_result.txt` |
| Modes 11 / 12 of the fast profile | a decode-speed trade, kept and labelled: +2.4-3.1 points of raw on light fine-tunes for 2.2-2.6x decode; profile `2` is the choice without them | `research/finish/PREDICTION_m1112.md` |
| Block form 14 (format addition, `finish` only) | kind 0: half-precision files of bfloat16 weights 84.8 -> 67.3 %; kind 1 (compact): single bfloat16 files 0.61-0.80 % smaller, 0.62-0.92 points below ZipNN, decode 0.64-0.67x of the compact profile before | `research/finish/FORM14.md`, `PREDICTION_joint.md` |
| Optimizer rules on a click model with embedding tables | dense Adam / AdamW checkpoint deltas -60..-74 % at 1-10 steps, -31..-40 % at 100; nothing for SparseAdam / Adagrad | `research/finish/PREDICTION_recsys.md` |

## 4. What it means for ML in general

1. **Single-file lossless coding of weights is nearly exhausted.** In bf16 the sign and the 7 mantissa bits are
   close to random; only the exponent compresses. Every good coder lands near 65 % of raw, and the best ones
   differ by 1-2 %. Activations and KV caches hit the same wall at ~1.5x.
2. **Factors, not percent, come only from a second, related file**: the previous checkpoint, the base model,
   the finest quant or the F16 of the same weights. The money is in relations between files - model hubs
   (HF is moving ~20 PB to Xet, which deduplicates identical chunks only), frequent training checkpoints,
   many fine-tunes of one base.
3. **Where precision can be dropped, the field already drops it** (fp8, 4-bit Adam, quantisation). Lossless
   remains where exactness is the product: hubs and archives, reproducibility, bit-exact resume.

## 5. Open work, in order of value

1. **The integer coder in the GGUF repo mode.** The coder exists since 2026-12-02 (`mlcodec.ints`); the GGUF law and
   code residuals are coded through it (container version 7). What remains is a real repository run to measure.
2. GGUF: the custom types some uploaders invent accepted as opaque blocks. (A reference per TENSOR NAME instead of
   per file is done: `mlcodec/gguf_repo.py`.)
3. (closed 2026-12-03: the differing blocks when re-quantising were fused products, unsigned-byte levels and an F16
   reading - see "Exact re-quantisation" above.) Open instead: the 1-2 % of blocks of unsloth's files, and the speed
   of the codebook quantiser (3-10 MB/s).
4. The 2-D median predictor of the whole-number front end, in C (it is what gave the study's best ERA5 numbers; its
   inverse is one pixel at a time, so Python cannot carry it).
5. Format freeze and patent decision before anything is published (licence chosen 2026-12-02: PolyForm Noncommercial 1.0.0 + paid commercial licence, LICENSE.md).

## 6. Where things are

- Code: this repository. (Repository location and branch names are the owner's; see `git`.)
- Every benchmark round: `research/ckpt-pub/` (`payload*/` scripts, `results/` decrypted outputs, `fork*/`
  parallel sessions, `fork/t4job/` Colab jobs with their `PREDICTION_*.md` written before each run).
- The original checkpoint study: `research/industry-checkpoints/`.
- History of each release: `CHANGELOG.md`; decoder speed work: `PERFORMANCE.md`; format: `SPEC.md`.

## Prior art for the GGUF repo mode (found 2026-12-03)

The idea "keep a recipe and a patch instead of the quantised file" is published: ggufpacker (2026-07-06) and
arXiv 2610.19498 (2026-10-14). What is and is not different here: `research/codec_free/PRIOR_ART_gguf_recipe.md`.
No claim of novelty for the idea may be made.

## Speed of exact re-quantisation and the verifier question (measured 2026-12-03, laptop, one thread)

- Against ggml's own quantiser (tag b4100 compiled here, same 4096 real blocks): the port runs at 0.64-1.96 x its
  speed over the seven codebook types, median about 1.0 (IQ2_XS and IQ1_M faster, IQ3 slower). A tool that
  regenerates by calling llama-quantize is therefore not faster a thread. `research/intcoder/cbx/refspeed.py`.
- Where the time goes (cycle counters): the neighbour search 33-58 %, lattice lookup 12-26 %, sums 8-13 %, rounding
  2-6 %. Tried and dropped: -O3 (nothing), AVX2 instruction set (+18 % on IQ3 only), a certified winner over a range
  of scales (same bytes, no gain), lanes over the scale candidates (ceiling below 1.25 x, not built).
- The packer no longer re-quantises its samples: N blocks of work for a tensor of N blocks instead of N + 2304.
- LAB ONLY, a format decision: a rebuild hint (which scale candidate won, 1.8-4.8 bits a sub-block = 3-11 % of the
  tensor) makes the rebuild of IQ2 / IQ3 tensors 2.8-9.8 x faster with the same bytes. `research/intcoder/cbx/hintlab.py`.
- Verifier ("is this quant an exact derivation of those weights, build unknown"): evaluation, the verdict on 35 real
  fixtures and the tamper test in `research/codec_free/VERIFIER_evaluation.md`. 29 fixtures at 100 %; honest Q4_K /
  Q5_K of one uploader still show 2-3 unexplained blocks in 32,756; metadata is not checked. Not a product yet.
