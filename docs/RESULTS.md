# Results the project claims

One row per claim. Numbers are copied, unrounded, from `STATUS.md`, `FINDINGS.md`, `PERFORMANCE.md`,
`CHANGELOG.md` or a file under `research/` / `benchmarks/results/`; nothing here was measured for this document.

**Label.** MEASURED = the source document says a real run with a bit-exact round trip produced it. COMPUTED =
entropy or arithmetic on real data, no coder built (an emulated format measures quality only). The label is the
source document's; the last column says whether I found the number in a raw file.

**Evidence column.** `rN` stands for `research/ckpt-pub/results/rN_result-<runner>.txt` (four runners per round:
`ubuntu-latest`, `ubuntu-24.04-arm`, `macos-latest`, `windows-latest`). Marks: **[seen]** = I opened the file and
found the number; **[exists]** = the file for that round exists, I did not open it; **[none]** = no results file
found in the repository; **[outside]** = the source says the evidence is outside this repository.

Rows that conflict with another document or with the raw file are flagged "see D x.y", pointing to
`DISCREPANCIES.md`.

## 1. Single tensors and files

| # | Claim | Ours | Label | Data, machine | Baseline | Evidence |
|---|---|---|---|---|---|---|
| 1 | bfloat16 safetensors, single file, size | 65.07-66.39 % (STATUS: 65.1-66.4 %) | MEASURED | 8 files, 0.7-3.1 GB; GitHub runner | ZipNN 65.48-66.62 %; HF Xet BG4-LZ4 84.54-86.81 %; zstd -19 74.55-76.25 % | `r58b` [seen] |
| 2 | "fp32 single file" size | 76.9 % | MEASURED | OLMo-2 7B, true 32-bit, 512 MB; AMD EPYC 9V45, 4 threads | ZipNN 79.2 % | `r12` [seen]: the row is "from previous", not single file. **See D 1.1** |
| 3 | float32 single file, as the raw file has it | fast 83.15 %, compact 83.01 % | MEASURED | as row 2 | ZipNN 83.16 % | `r12` lines 12-15 [seen] |
| 4 | 16-bit values in float32 (Pythia-70m), against the previous step | compact 60.32 % | MEASURED | 282 MB; as row 2 | ZipNN 67.92 % | `r12` lines 26-29 [seen]. README.md quotes this as "16-bit size 60.3 % vs 67.9 %". **See D 1.1** |
| 5 | Speed, fp32 change, 4 threads, encode / decode | 1699 / 3480 MB/s | MEASURED | as row 2 | ZipNN 608 / 1228 MB/s | `r12` [seen] |
| 6 | Speed, 16-bit single decode, 4 threads | 8062 MB/s | MEASURED | 70.4 M 16-bit values; as row 2 | ZipNN 9667 MB/s (ours x0.83: "the one speed loss") | `r12` [seen] |
| 7 | Speed, tensor identical to its reference | 17 / 15 GB/s | MEASURED | round 37 | ZipNN 0.8 / 1.2 GB/s | `r37` [seen: ZipNN 819 / 1172 MB/s; ours not located] |
| 8 | Fine-tuned weights alone (low-half dictionary) | 70.75 % (was 82.15 %) | MEASURED | Pythia-70m fine-tune, 30 M values, fast, one thread, EPYC 9V45 | ZipNN 0.5.4: 72.84 % | `r30`, `r32`, `r35`; `benchmarks/results/server-0.2.11/` [seen by search] |
| 9 | Adam moments alone | m 60.3 %, v 60.8 % (were 83.8 / 84.5) | MEASURED | Pythia-70m fine-tune, 1100 steps | ZipNN 64.1 / 62.6 % | `r27`, `r28` [seen by search]; CHANGELOG 0.2.10 gives m 60.2 |
| 10 | Zero / mixed-width wrappers on built files | 57.71 / 68.19 / 55.07 / 44.70 / 45.78 % | MEASURED | files built from real weights, 30 M values | ZipNN 68.68 / 74.68 / 66.68 / 53.91 / 56.14 % | `benchmarks/results/server-0.2.10/` [exists] |
| 11 | 16-bit single decode, short-code path (withdrawn in 0.2.7) | 2375 to 2563 MB/s median | MEASURED | 70 M float16, one thread, laptop | previous build | `benchmarks/results/short8-ab-single.json` [exists] |
| 12 | Cost of the checked decoder | "4-15 % decode" (FINDINGS); e.g. fp32 delta 997 to 953 MB/s | MEASURED | EPYC 7763, Neoverse-N2, one thread | unchecked round-12 source | `benchmarks/results/server-0.2.7/` [exists] |
| 13 | Profile `auto` | never worse than the better profile by more than 1.9 % | MEASURED | FINDINGS.md section 1 | fast and compact | `r48`, `r51`, `r54`, `r55` mention auto [exists; figure not located] |
| 14 | Mode 13 share of the gain | "the whole size gain since 0.2.9 (0.6-6 %)" | MEASURED | rounds 50 / 52 ablation | mode 0 | `r50`, `r52` [exists] |
| 15 | Modes 11 / 12 in the fast profile | light fine-tunes: 0.0936 against 0.0701 without them (lr1e-5), 0.1163 against 0.0857 (NuExtract-1.5-tiny): +2.4-3.1 points of raw, decode 2.2-2.6x faster; heavier fine-tunes unchanged. ("0.0666 to 0.0936, +40 %" compared with version 0.2.9, whose fast profile wrote compact blocks there) | MEASURED | five real fine-tunes, free 4-core server | the same build without the byte forms; compact | `research/finish/results/m1112_result.txt` [seen]; `r53` ubuntu [seen: A / B / C / D sizes and speeds] |

## 2. Checkpoints and fine-tunes against a reference

| # | Claim | Ours | Label | Data, machine | Baseline | Evidence |
|---|---|---|---|---|---|---|
| 16 | Consecutive checkpoints, ULPack's Table 2, 6 rows, compressed / raw | 0.5504 / 0.5126 / 0.3221 / 0.4095 / 0.7820 / 0.5994 | MEASURED | the repositories and pairs of ULPack's Table 2; GitHub runner | ULPack 0.5705 / 0.5267 / 0.3255 / 0.4167 / 0.7920 / 0.6012 (from its paper) | `r43`; `benchmarks/results/server-0.2.12/r43_...` [seen: 0.5504, 0.4095, 0.7820, 0.5994] |
| 17 | Speed against ULPack | compact profile 5.9x encode / 8.7x decode (257 / 339 against 43.2 / 38.9 MB/s); the fast profile decodes 16x faster but its files are larger than ULPack's on that row | MEASURED ours; ULPack's figure is from its paper, on another machine, and ULPack has no public code | one thread, the eight BLOOM 10k pairs | ULPack's published speed | `r43` ubuntu [seen: the speed line holds all four figures]. "6-10x" (STATUS) and "9-16x" (paper draft) were the same line read two ways; both replaced 2026-12-03. D 1.5 closed |
| 18 | Fine-tune against its base, bfloat16 | 44.9-45.8 % | MEASURED | two SmolLM2-type pairs; GitHub runner | ZipNN 54.4-54.9 % | `r9`, `r8` [seen]; STATUS cites round 12. **See D 1.4** |
| 19 | Fine-tune against its base, bfloat16 (wider set) | median ~24 %, best 6.7 % | MEASURED | rounds 36, 45 | ZipNN 54.4-54.9 % (carried over) | `r36`, `r45` [exists]. **See D 1.4** |
| 21 | Qwen2.5-7B fine-tunes (6) | median 35.1 % | MEASURED | round 49 | - | `r49` [exists] |
| 22 | True fp32 pretraining, OLMo-2 7B, 1000 steps apart | 76.7 % (10k steps 81.3 %; late 1B stage 57-59 %) | MEASURED | "ckpt servers" | ZipNN 79.2 %, single 83.2 % (late 64-66 %) | `research/industry-checkpoints/` [exists]; `r12` [seen: compact 76.65] |
| 23 | 16-bit values stored as 32-bit, 1000 steps | 25.6-30.1 % | MEASURED | "ckpt servers" | ZipNN 31.6-35.1 %, single ~42 % | `research/industry-checkpoints/THREAD1_SUMMARY.md` [exists] |
| 24 | Whole AdamW checkpoint against an earlier one: plain / rules by name / rules from data | 1 step 35.17 / 30.63 / 29.50; 10 steps 42.70 / 37.86 / 35.61; 100 steps 48.73 / 44.72 / 41.46 % | MEASURED | Pythia-70m fine-tune, 845 MB, fast profile | plain reference | `r32`, `r35`; `benchmarks/results/server-0.2.11/` [seen by search] |
| 25 | Optimizer-rule prediction on dense large pretraining (6.9B) | no gain; costs +7-24 % load, +20-31 % save | MEASURED | Deep Ignorance 6.9B; Xeon 8573C for the timings | plain reference | `f12` [exists] |
| 26 | Toy optimizer survey, 10 steps | AdamW weights 36.3 to 6.8 %; SGD momentum 39.4 to 13.5 %; Adamax 28.6 to 0.02 %; RMSprop 33.7 to 0.5 %; ASGD 16.9 to 1.5 % | MEASURED (toy model) | embedding 20000 x 64, torch 2.5.1 | plain reference | `benchmarks/optimizer_survey.py`; results file not identified |
| 27 | Step-distance table | 1 step 58 %, 10 steps 63 %, 1000 steps 73 %, 10000 steps 77 % | MEASURED | FINDINGS.md section 7 | - | not identified |
| 28 | Local checkpoints, delta | 75.6-83.5 % | MEASURED | four local `.pt` checkpoints, Linux container | zstd -3 91.9-92.6 %; ZipNN byte mode 82.8-83.4 % | `benchmarks/results/checkpoints-pt-multi.json` [exists] |
| 29 | End-to-end load, 1.6 GB | 2.31 s, of which C decode about 0.35 s at 4 threads | MEASURED | PERFORMANCE.md "Practical importance" | - | not identified |
| 30 | Whole checkpoints through the module, Pythia-70m, 76 tensors | single 41.9 %, against the previous step 30.3 % | MEASURED | EPYC 7763 / Xeon 8370C, 4 threads (CHANGELOG 0.2.7) | ZipNN 42.2 % / 35.1 % | `benchmarks/results/server-0.2.7/` [exists] |
| 31 | Tied tensors stored once | 2.78 MB for a bf16 8192x256 tied pair (the documents named 2048x256, which writes 0.695 MB) | MEASURED | synthetic pair | two coded copies 5.56 MB | `research/finish/results/claims_server_result.txt` [seen: 2.779 and 5.557 MB]. D 1.9 closed for this row |
| 32 | Integer tensors coded instead of raw | int64 ids 32.4 %, int32 ids 64.0 %, uint16 ids 82.9 %, int32 indices 50.5 %, 0/1 mask 15.8 % | MEASURED | 4 M synthetic values each | lzma 22.4 / 44.4 / 80.9 / 26.1 / 3.7 % (better) | commit 2d07ab1, docstring [none]. **See D 1.9** |
| 33 | Memory held between saves with `ref_dir` | 1.18x to 0.02x of the checkpoint | MEASURED | round 47 | old writer 2.08x; torch.save 0 | `r47` [exists; figure not located] |
| 34 | Coded reference: sizes held | float32 ~0.77x, bfloat16 ~0.65x, 16-bit-valued float32 ~0.3x | stated in a docstring | `mlcodec/torch_ckpt.py:1193-1195` | raw copy 1.0x | `research/ckpt-pub/fork/t4job/out_mem/` [exists] |
| 35 | MoE experts against the dense base | 37.1 %; base + whole MoE = 2.23 base models | MEASURED | 22 549 M values; Colab | as published 3.34 | `research/ckpt-pub/colab/moe_results.txt` [seen] |

## 3. Exact replay, compact-state training, lossy resume

| # | Claim | Ours | Label | Data, machine | Baseline | Evidence |
|---|---|---|---|---|---|---|
| 36 | Exact per-step checkpoint (replay + correction) | 1.08-1.16 B/param, corrections below 0.0003, every value restored | MEASURED | ten stored GPU captures (A100, T4; torch 2.5.1 and 2.14.1; samples of every 16th / 64th value) | plain delta 6.3-7.2; raw 12 | `research/finish/results/replay_shipped_results.txt` [seen]. The earlier 1.31 (torch-CPU replay prototype) and 1.017 (C replay, laptop capture not kept) have no raw file. D 1.2 closed |
| 37 | Recipes reproduce PyTorch CUDA kernels | 100.0000 % of w / m / v on 35.8 M values | MEASURED | RTX 4050, torch 2.5.1; T4 and A100 for `adamw_fused32` | torch CPU optimizer 54-89 % | `research/ckpt-pub/fork/replay/gpu_*` [exists] |
| 38 | Replay bits identical across platforms | 4 platforms; 44 / 44 test-file runs | MEASURED | GitHub runners, fork runs 45909911058, 45910469789 | - | run ids in STATUS.md; logs not in the repository as far as I found |
| 39 | Replay damaged files | 750 / 750 rejected, 0 harmless, 0 wrong | MEASURED | `tests/test_replay.py`; raw `research/ckpt-pub/results/f15_result-ubuntu-latest.txt` (4 platforms) | - | 750 trials (5 kinds x 150); `bad == 0` |
| 40 | Compact-state training | 4 B/param persistent instead of 12; GPU peak 26.4 to 9.5 GB (Pythia-1B); ~5 of 800 steps lost (160m); 7B full fine-tune in 18.2 GB | MEASURED | fork 2, Colab | 8/4-bit Adam shipped elsewhere | `research/ckpt-pub/fork2/` [exists; figures not located] |
| 41 | Lossy checkpoint for resume | 2.4x smaller, costs ~5 training steps (of 800) | MEASURED, small scale only | Pythia-70m | - | `g1` [exists; figure not located] |

## 4. Versions on one GPU

| # | Claim | Ours | Label | Data, machine | Baseline | Evidence |
|---|---|---|---|---|---|---|
| 42 | Switch time | 7.9-9.7 ms | MEASURED | SmolLM2-360M versions, L4 | full upload 58.7 ms (STATUS: 59 ms) | `research/ckpt-pub/colab/kernel_results.txt` [seen] |
| 43 | Whole foreign version | 36.7 ms (was 1028 ms before the kernel) | MEASURED | Qwen2.5-Math-1.5B on Qwen2.5-1.5B, T4 | full copy 253 ms (raw: 252.6) | `research/ckpt-pub/fork/t4job/out_whole/out__versions_results.txt` [seen] |
| 44 | Size of a version | 12.5-78.6 % of a full copy for the 15 fine-tunes related to their base in bits, median 27.4 % (light 15.6-27.4 %, Instruct-type 58.2-58.7 %); a full copy for the four unrelated ones; all 19: median 47.0 %; 12 versions on a T4: median 32.3 %; kernel on an L4: 12.6 / 26.0 / 58.4 %; Qwen2.5-7B: 6.2-100 %, median 48.3 % | MEASURED | community fine-tunes of four bases; rounds 47, 49; T4 and L4 | full copy | `research/finish/results/versions_sizes.txt` [seen: parsed from `r47`, `r49`, `research/ckpt-pub/colab/card_T4.txt`, `card2_*.txt`, `kernel_results.txt`]. The three earlier forms were subsets of these files. D 1.6 closed |
| 45 | Serving throughput | only 1.07-1.25x | MEASURED | same | - | `research/ckpt-pub/fork/t4job/out_whole/` [exists] |
| 46 | GPU test suite | `test_versions.py` 9 / 9 incl. kernel == CPU fallback | MEASURED | Colab T4, 2026-12-01 | - | `research/ckpt-pub/fork/t4job/out_whole` [exists] |

## 5. GGUF repo mode

| # | Claim | Ours | Label | Data, machine | Baseline | Evidence |
|---|---|---|---|---|---|---|
| 47 | Qwen/Qwen2.5-0.5B-Instruct-GGUF, 9 files, 5.37 GB | 18.6 % of the repo (1.000 GB); F16 reference 66.2 % of itself; quants 0.98-8.2 % | MEASURED, every file sha256-exact | Colab, Python code; pack 17 / rebuild 19 MB/s | Xet BG4-LZ4 on GGUF 99.0-99.9 % (other files, round 58b) | `research/gguf/run2_results.txt` [seen: 18.61 %] |
| 48 | Same without the F16 (Q8_0 as reference) | 17.5 % of those 8 | MEASURED | Colab | - | `research/gguf/run2_results.txt` [seen: 17.50 %] |
| 49 | bartowski/Llama-3.2-1B-Instruct-GGUF, 18 files, 17.16 GB | 29.3 % (5.025 GB) | MEASURED, 33 / 33 rebuilds exact over both repos | Colab; pack 10 / rebuild 19 MB/s | - | `research/gguf/run2_results.txt` [seen: per-file rows] |
| 50 | Same without the two gaps | ~17-18 % | COMPUTED (subtraction, not run) | - | - | STATUS.md |
| 51 | 11 Hub repositories, 108.9 GB, 105 rebuilds exact | 51.67 % (commit message: 51.7 %); standard repos 15.6-24.7 % | MEASURED | Colab | Xet emulation 81.02 %; zstd-9 long 82.55 % | `research/gguf/run3_11repos_results.txt` [seen] |
| 52 | Law prediction on real files | Q4_K_M 8.99 to 1.71 %, Q5_K_M 5.98 to 0.01 %, Q8_0 4.83 to 1.49 %, Q6_K 6.59 to 3.10 % of their size | MEASURED | Qwen3-ASR-1.7B, vs run 3 | law bytes stored as they are | `research/ckpt-pub/fork/t4job/out_gguf6/` [exists] |
| 53 | Quants against the repo's own F16 with the uploader's llama.cpp and imatrix | Q8_0 147 / 147 tensors identical; Q6_K / Q4_K_M 99.79 / 99.05 % of blocks; ~0.3-1.1 % of the file to store | COMPUTED | bartowski Llama-3.2-1B, llama.cpp b3821 | - | `r63b` [seen: 147/147, 99.79] |
| 54 | Quant against the finest quant | residual 0.08 bits/code (Q4_K), 0.19 (Q5_K), 0.35-0.39 (Q6_K); 12.6-14.5 % of its size | COMPUTED | round 59b | Xet: 0 of this | `r59b` [seen] |
| 55 | Single GGUF file, any coder | floor 93-97 % of raw | COMPUTED | round 59b | - | `r59b` [exists] |
| 56 | Hub survey | top 300 GGUF repos = 66.7 TB; F16/BF16 exists for 88.5 % of bytes; 49 % split repos; named llama.cpp release 12.9 % | MEASURED (metadata) | Hub API | - | `research/gguf/gguf_survey.json`, `survey_2026-12-01.txt` [exists] |

## 6. Whole-number rules and the integer coder

| # | Claim | Ours | Label | Data, machine | Baseline | Evidence |
|---|---|---|---|---|---|---|
| 57 | `mlcodec.rules` on ARCO-ERA5 fields | 25.66 to 11.43, 18.14 to 10.57, 16.73 to 9.88, 14.41 to 6.42 bits a value; -41..-56 % vs the archive, -25..-28 % vs xz on three of four | MEASURED per FINDINGS | 4 fields | archive; xz | `benchmarks/rules_real.py` (script) [none]. **See D 1.9** |
| 58 | ERA5 (study, outside the package) | 4.7-8.9 bits/value vs 14-26 stored (-56..-72 %); -30..-58 % vs pcodec | MEASURED per FINDINGS | ARCO-ERA5 | stored; pcodec | [outside] |
| 59 | Silesia `sao` | 2.11 MB (2,110,072 bytes) | MEASURED per FINDINGS, one file | `sao` | OpenZL trained 3.52 MB (3,516,649); pcodec 3.85; xz -9e 4.43 | [outside] |
| 60 | Server-monitoring rates | 5.67 bits/value | MEASURED per FINDINGS | 18 held-out servers | pcodec 7.84 (-27.6 %); zstd -19 7.61 | raw file outside this repository, archived 2026-12-03: `ffmpeg-dcx` branch `labs-archive`, `research/labs/industry/telemetry2/results/westermo_heldout.txt` [seen: 5.671 against 7.837 bits a value, -27.6 %]. "-28 %" was its rounding. D 1.8 closed |
| 61 | SDSS floats | -60 % (-60.6 % in `rules.py`) | MEASURED per FINDINGS | SDSS | - | [outside] |
| 62 | Integer coder `fdli`, checkpoint-style tensors, % of raw | int64 ids 19.62; int32 ids 39.24; uint16 ids 74.91; int32 indices 0..255 25.01; 0/1 mask 3.13; int64 arange 0.00; bool triangle 0.05; int8 weights 79.82 | MEASURED (one laptop; 1584 round trips exact) | 4 M synthetic values each | lzma, same machine: 22.44 / 44.44 / 81.26 / 26.16 / 3.66 / 3.07 / 0.07 / 81.12; float path before: 32.4 / 64.0 / 82.9 / 50.5 / 15.8 | `research/intcoder/test_fdli.log` [seen] |
| 63 | Integer coder on ERA5 whole numbers, bits per value (first sample of each of 4 fields) | direct `fdli` 8.537 / 7.598 / 5.920 / 4.245; through `mlcodec.rules` 8.592 / 7.614 / 5.891 / 4.283 | MEASURED (one laptop) | ARCO-ERA5 surface fields | median + pcodec as in the study 8.815 / 7.985 / 6.231 / 5.073; package before 11.384 / 10.558 / 9.855 / 6.229; archive 25.66 / 18.14 / 16.69 / 14.21 | `research/intcoder/test_fdli.log`, `era5_package.log` [seen]. See D 0.2 |
| 63a | The same design on paper, before the C | tensors 19.62 / 39.25 / 74.93 / 25.00 / 3.13 %; ERA5, median predictor with best contexts 8.873 / 7.883 / 6.526 / 4.244; best predictor per field 8.553 / 7.618 / 5.893 / 4.244 | **COMPUTED** (ideal code lengths, no coder) | same data | lzma 22.57 / 44.79 / 81.33 / 26.72 / 3.70; pcodec causal 8.823 / 7.989 / 6.244 / 5.074 | `research/intcoder/cost_model.log`, `postmortem1.log` [seen] |
| 63b | Integer coder, damaged streams | 3000 tried: 2999 refused, 1 decoded to the right values, 0 wrong | MEASURED (one laptop) | bit flips, cuts, overwritten bytes | - | `research/intcoder/test_fdli.log` [seen] |

### Integer coder on real token-id streams

**MEASURED**, bit-exact round trip; bits per token (int32 array; raw = 32); source file
`research/codec_free/tok_result_3_optimal_parse_long_window_ranks.txt` **[seen]**. Four streams, **3 M tokens each**
(12.0-12.2 M characters); token ids; mode `tok job 0`, **4 cpus, AMD EPYC 9V74 80-Core Processor, Python 3.12.16,
mlcodec 0.2.11**, integer coder available. "package now (optimal parse, long window, rank form)" = `mlcodec.ints`
with the copy parse and rank form; "plain coder without copy mode" = `plain coder` in the source file (`_one`
plain `FDLI`, no `FDLZ`/`FDLR`); speeds as printed (all threads; `encode` MB/s, `decode` MB/s, `lzma decode`
MB/s, `zstd decode` MB/s). Nothing here was re-measured for this document.

| stream | ours now | lzma -6 | xz -9e | zstd -19 | pcodec | plain coder without copy mode | encode MB/s | decode MB/s | lzma decode MB/s | zstd decode MB/s |
|---|---|---|---|---|---|---|---|---|---|---|
| GPT-2 code (`gpt2`, 12.0 M chars) | 2.74 | 2.74 | 2.62 | 2.99 | 7.61 | 9.41 | 11 | 626 | 328 | 1946 |
| GPT-2 docs (`gpt2`, 12.2 M chars) | 3.69 | 3.66 | 3.60 | 4.08 | 9.92 | 10.78 | 11 | 618 | 284 | 1899 |
| Qwen2.5 code (`Qwen/Qwen2.5-0.5B`, 12.0 M chars) | 5.09 | 4.85 | 4.81 | 5.46 | 11.14 | 11.82 | 11 | 486 | 217 | 1494 |
| Qwen2.5 docs (`Qwen/Qwen2.5-0.5B`, 12.2 M chars) | 4.02 | 3.95 | 3.91 | 4.43 | 11.14 | 11.35 | 12 | 607 | 259 | 1952 |

**Where we are behind, plainly.** Against `lzma -6`: tied on GPT-2 code (2.74), behind on the other **three of
four** streams by **0.8-4.9 %** (GPT-2 docs 3.69 vs 3.66; Qwen2.5 code 5.09 vs 4.85; Qwen2.5 docs 4.02 vs 3.95).
Against `xz -9e`: behind on **all four** by **2-6 %** (GPT-2 code 2.74 vs 2.62; GPT-2 docs 3.69 vs 3.60; Qwen2.5
code 5.09 vs 4.81; Qwen2.5 docs 4.02 vs 3.91). We are ahead of `zstd -19` on every stream (2.74 vs 2.99; 3.69 vs
4.08; 5.09 vs 5.46; 4.02 vs 4.43) and of `pcodec` everywhere (7.61-11.14), and far ahead of the plain coder
without copy mode (9.41-11.82). **Encode is 11-12 MB/s** (11, 11, 11, 12). Decode is 486-626 MB/s for us against `lzma decode` 217-328 and
`zstd decode` 1494-1952 on the same runs. These speeds are this file's measurement, not re-run. (MATH.md 15.8 has
separate, older laptop figures; not reconciled.)

## 7. Closed directions (measured, with the reason in STATUS.md)

| # | Claim | Number | Label | Data, machine | Compared with | Evidence |
|---|---|---|---|---|---|---|
| 64 | Activations, lossless | ~1.5x on every tensor type; layer difference worse (1.40x vs 1.49x) | MEASURED | Colab T4 | LCT-style exponent coding (equal) | `research/ckpt-pub/fork/t4job/out_act2/out__act2_results.txt` [seen: 1.49x] |
| 65 | Activations, cheap fp8 prediction + exact correction | 2-3x | COMPUTED, not run | - | - | STATUS.md |
| 66 | KV cache, lossless | bf16 67 % (1.5x), fp16 85.7 % | MEASURED | round 61b | lossy 4-bit KV (KIVI) 4x | `r61b` [seen: 67.03-67.60 %, 85.67-85.74 %] |
| 67 | Tokenised training data | our float path 61 %; order-1 worse than order-0 | MEASURED | round 62 | xz -9 24.8 % | `r62` [seen by search] |
| 68 | CPU+GPU placement for generation | 1.7-2.0 tok/s | MEASURED | real 7B, T4 | llama.cpp F16 4.0-5.0, Q4_K_M 24 | `research/ckpt-pub/fork/place/` [exists] |
| 69 | Low-rank part + lossless residual | no gain (best case -0.3 pt) | MEASURED | round 57 | plain delta | `r57` [exists] |
| 70 | Fused decode + matmul on GPU | 6.8 ms | MEASURED | one card | DFloat11 10.9 ms; NWC, MINE, Glyd faster | `research/ckpt-pub/fork/gpu_vs_df11_result.txt` [exists] |
| 71 | GPU decode, interleaved prototype layout | 52-66 GB/s; shipped format ~1 GB/s on a card | MEASURED on a prototype, not fdl4 | - | naive layout 13-18 GB/s | `research/ckpt-pub/fork/gpu_*_result.txt` [exists] |

## 8. Other data types (FINDINGS.md section 6, "the dcx family: separate codecs")

FINDINGS.md lists these as measured wins and losses of related codecs that are **not in this repository**. They
are repeated here only so that the table is complete; none has evidence here.

| # | Data | Claimed | Baseline | Evidence |
|---|---|---|---|---|
| 72 | Robot joint logs | -72 % vs shipped Parquet; -18 / -30 % vs pcodec | Parquet, pcodec | [outside] |
| 73 | EEG, 23 channels | -19 % | FLAC | [outside] |
| 74 | Brain probe, 385 channels | 4.229 b/s | FLAC-12 4.469; JPEG-XL 4.331; TTA 4.405; mtscomp 5.899 | [outside] |
| 75 | BC7 textures, 72 files | 58.6 % plain / 46.2 % RDO; decode 0.3 MB/s | tuned xz 67.75 / 50.9 % | [outside] |
| 76 | RealSense depth | -12.8 % | JPEG-XL | [outside] |
| 77 | CT abdomen | -11.7 % (chest fails) | - | [outside] |
| 78 | Audio, 16 songs | -1.90 % vs WavPack, -3.39 % vs FLAC; Monkey's extra high better by 0.77 % | WavPack, FLAC, Monkey's Audio | [outside] |
| 79 | Audio stems | -8.2 % vs WavPack, -10.1 % vs FLAC | WavPack, FLAC | [outside] |
| 80 | Video, 9 Xiph clips | faster than x264 ultrafast on 9/9 Intel, 7/9 AMD | x264 ultrafast (files 24-27 % bigger) | [outside] |
| 81 | Measured losses | DAS seismic 23.75 vs WavPack 22.41 b/s; Ambisonics ties FLAC; hyperspectral +2 %; camera RAW -1.5 %; Kinect v1 fails; tokenised text loses to xz | as named | [outside] |

## 9. Verification claims

| # | Claim | Number | Label | Evidence |
|---|---|---|---|---|
| 82 | Test files | "14 / 14 pass" on the laptop, 2026-12-01 | MEASURED | STATUS.md; there were 18 `tests/test_*.py` at `876f9ae`, 19 after `abd076b`. **See D 2.16** |
| 83 | Sanitizers on damaged inputs | e.g. 0.2.7: 21 800 damaged inputs per system (round 15), 9 000 (round 16), no report | MEASURED | `benchmarks/results/server-0.2.7/` [exists] |
| 84 | Coded bytes identical on four systems and across thread counts | 34 cases (round 30), 26 (round 33) | MEASURED | `benchmarks/results/server-0.2.11/` [exists] |
| 85 | Robustness checks | `test_robustness.py`: 126 PASS (0.2.1-0.2.6), 129 with torch (0.2.7) | MEASURED | CHANGELOG.md |

## Scope note

The brief for this table restricts it to the four documents named at the top and to `research/`. `README.md`
("Measured standing") and `paper/mlcodec.tex` contain further figures (20 public fine-tunes, per-thread speeds
against ULPack, an application timing on Pythia-410m); they are not copied here. Where they conflict with the rows
above, `DISCREPANCIES.md` gives both sides. Row numbers are labels only (20 is unused).

`CHANGELOG.md` contains several hundred further speed and size figures in its per-release "Verified" sections
(encode / decode MB/s per machine and data set). They are not repeated row by row; each such section names its
folder under `benchmarks/results/server-0.2.x/`. If a figure there matters to a reader, take it from the
changelog together with that folder.
