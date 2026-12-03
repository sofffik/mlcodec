# Every finding, and whether it is in the package

Goal this file serves (Sofi, 2026-12-01): **one codec package that uses every finding we made and that did not
make anything worse.** So each row below carries a status, not just a number.

Labels: **measured** = real run, bit-exact round trip; **computed** = entropy/arithmetic on real data, no coder;
**not built** = idea only. Status: IN = in the shipped package; PARTLY = in, but gated or incomplete;
OUT = measured worse or no gain, deliberately excluded; MISSING = non-harmful finding not yet in the package.

Companion files: `STATUS.md` (one-page state), `CHANGELOG.md` (per release), `SPEC.md` (format),
`research/` (raw outputs per round).

---

## 0. The one principle behind almost every win

Every win we have is the same move: **find the rule that generated these numbers, store the rule and the small
residual.** Every closed direction is a case where no such rule exists.

| Data | The rule that was recovered | Gain | Where |
|---|---|---|---|
| Silesia `sao` | float = whole number x constant step (+ ulp correction) | 2.11 MB vs OpenZL trained 3.52 (-40%), byte-exact | `src\sao2.py` (outside the package) |
| ARCO-ERA5 weather | float32 field = reference + n x step, n is 16-bit | 4.7-8.9 bits/value vs 14-26 stored (-56..-72%); -30..-58% vs pcodec | `C:\tmp\industry\era5` (outside) |
| Server monitoring | value = counter increase x 1000 / shared scrape window | 5.67 bits vs pcodec 7.84 (-27.6%) on 18 held-out servers | `src\metrics2.py` (outside) |
| SDSS floats | inverted calibration | -60% | industry study (outside) |
| Fine-tuned weights | every weight x float32(1-lr*wd) each step | untouched weights reproduced bit-exact, 100.0000% of 11.2M; 82.15 -> 70.75% | wrapper kind 4, IN |
| Adam second moment | v x beta2^K where the gradient was exactly zero | whole checkpoint 35.17 -> 29.50% (1 step) | `_find_rule`, `fdl4_predict`, IN |
| One optimizer step | replay the step in C, store the correction | 1.08-1.16 B/param vs 6.3-7.2 for a delta (shipped module on stored GPU captures) | `mlcodec.replay`, IN |
| GGUF quant codes | code = affine law of the finer quant's reconstruction | 0.08 bits/code (Q4_K); **measured on real repos 2026-12-01: a quant the method understands costs 0.00-8.2% of its size** (Qwen repo 0.98-8.20%; bartowski 0.00% for a fully linked file; `research/gguf/run2_results.txt`) | IN (`mlcodec.gguf_repo`) |
| GGUF whole file | a published quant is a function of the float tensor, the importance matrix and the quantiser binary (which products its compiler fused, unsigned-byte levels, which float file it read) | **BUILT 2026-12-03**: ggml's searches re-run in the packer and the reader. Whole real blocks byte-identical: 100.000 % of 32 756 a type for all seven codebook types, IQ4_NL, IQ4_XS; K types and the 32-weight types 99.99-100 % of laws, 100.0000 % of codes. Whole importance-matrix repositories with the upstream float + matrix named (seven, 6.5-25.3 GB, three uploaders): **0.03-0.15 % of raw** (3.85-17.57 % before), every file sha256-exact. Cost: the codebook quantiser runs again, 3-10 MB/s of those tensors on 8 laptop threads | IN (`mlcodec.gguf_repo`, `docs/MATH.md` 13.10-13.12; `research/codec_free/PREDICTION_imxlaw.md`) |
| float32 holding 16-bit values | narrowing per block | part of the 16-bit paths | IN (known elsewhere: pcodec FloatQuant, ZipNN) |

**Where no rule exists, every coder lands in the same place.** bf16 weights ~65%, activations ~1.5x, KV bf16 67%:
the sign and 7 mantissa bits are near-random against every neighbour we tried (channel, token, previous layer).
That is why those rows are closed, and it is a result, not a failure.

---

## 1. IN the package, measured

| Mechanism | What it gives | Note |
|---|---|---|
| Mode 0 delta: symbol = bit length of the ordered-integer difference, context = reference exponent | the base delta coder | closely related to ULPack's base coder (independently arrived at); ULPack codes two further context bits, mode 0 codes only the bit length (those two bits are in mode 13) |
| **Mode 13**: symbol = (sign flipped, bit length, two bits below the leading one) on the MAGNITUDE difference | **the whole size gain since 0.2.9** (0.6-6%); below ULPack on all 6 rows of its Table 2 by 0.2-2.0 points | idea in ULPack App. G as tried-and-rejected (they estimated 0.13-1.41%); our joint symbol pays far more on far pairs |
| Zero wrapper (kind 9), mixed 16/32 wrapper (kind 10) | Adam m 60.3% vs ZipNN 64.1, v 60.8 vs 62.6 (were 83.8 / 84.5) | zero bitmask known (BitSnap) |
| Low-half dictionary (kind 4) | fine-tuned weights alone 82.15 -> 70.75% vs ZipNN 72.84 | not found published |
| Optimizer rules read off the data + floor | whole checkpoint 35.17 / 42.70 / 48.73 -> 29.50 / 35.61 / 41.46% at 1 / 10 / 100 steps | all of the gain is in the weights |
| `mlcodec.replay`: C replay of the step + correction | 1.08-1.16 B/param per step vs 6.3-7.2 for a plain delta, correction below 0.0003 (`research/finish/results/replay_shipped_results.txt`; the first prototype, replaying with torch's CPU optimizer, measured 1.31) | bit-identical on 4 platforms; 750/750 damaged files rejected |
| Three profiles + `auto:<storage MB/s>` | auto never worse than the better profile by >1.9% | its value is not having to choose |
| `mlcodec.versions`: ladder 1/2/4/8->16 + Triton kernel | a version costs 12.5-78.6 % of a full copy when it is related to its base in bits (15 fine-tunes, median 27.4 %): light fine-tunes 15.6-27.4 %, Instruct-type 58.2-58.7 %; unrelated ones a full copy (`research/finish/results/versions_sizes.txt`); switch 6-7x faster than a full upload | serving only 1.07-1.25x: the win is memory |
| `ref_dir` (reference on disk) + save-memory fixes | RAM held between saves 1.18x -> 0.02x of the checkpoint | without it, a 84 GB checkpoint held ~90 GB |
| **GGUF repo mode** (one reference seat per tensor, the finest occurrence; the block law predicted from the seat and kept as a difference; residuals against prediction; links for identical tensors; `laws="predict"` / `"fast"`; container versions 5-7) | **MEASURED on two real Hub repos 2026-12-01, every one of 33 rebuilds sha256-exact: Qwen2.5-0.5B-Instruct-GGUF 9 files 5.37 GB -> 1.000 GB = 18.6% of the repo** (with Q8_0 as the reference instead of the F16: 17.5%); **bartowski/Llama-3.2-1B-Instruct-GGUF 18 files 17.16 GB -> 5.025 GB = 29.3%** | Per file where the method understands the format: Q4_K_M / Q5_K_M / Q5_K_S / Q6_K_L **0.00%** (99% of the file linked), Q4_K_S 0.75, q8_0 0.98, q5_0 1.13, q3_k_m 1.62, Q3_K_XL 1.77, q6_k 2.99, Q5_K_L 3.65, Q8_0 4.12, q4_k_m 4.38, IQ4_XS 4.37, Q6_K 5.24, Q4_K_L 6.05, Q3_K_L 7.13, q4_0 7.30, q2_k 8.05, q5_k_m 8.20. **What drags the total:** the F16 reference itself 84.4%, three `Q4_0_4_4 / _4_8 / _8_8` files (now handled by the parser; this row is a dated 2026-12-01 measurement), IQ3_M 59.6% (this row is a dated measurement). Those four plus the F16 are 4.27 of 5.03 GB; the fourteen files the method does understand pack to ~5.7% together. Pack 10-17 MB/s, rebuild 19 MB/s (IQ4_XS only 1 MB/s). My prediction of 6-12% per repo was wrong because I had not counted the reference's own weight. |
| Checked decoder, stored blocks, per-block checksum | sanitizers clean, bytes identical on 4 systems, damaged input never silently wrong | costs 4-15% decode |
| **Tied tensors stored once** (2026-12-01, commit 747e264) | one tensor under two names costs one copy: a bf16 8192x256 tied pair writes 2.78 MB where two coded copies are 5.56 (`research/finish/results/claims_server_result.txt`) | the test is memory identity: exact, free, no digest of every tensor at save time |
| **Integer tensors coded, not stored raw** (integer coder `mlcodec.ints` / `src_c/fdli.c` since 2026-12-02; word-view `fdl4` fallback since commit 2d07ab1) | integer and boolean tensors of every width go through the integer coder first; through `mlcodec.rules` whole numbers are recovered and coded. See STATUS.md for measured sizes. | the old word-view `fdl4` path measured (of raw, `research/intcoder/test_fdli.log`): int64 token ids 32.4 %, int32 ids 64.0 %, uint16 ids 82.9 %, int32 indices 0..255 50.5 %, 0/1 mask in int32 15.8 % (was 100 % each); lzma on the same tensors 22.4 / 44.4 / 80.9 / 26.1 / 3.7 % (recorded; measured 81.26 / 26.16 on a regenerated set). A native integer path of our own is built (`research/intcoder/`). |

## 2. PARTLY in: present but gated, or a trade

| Mechanism | The catch |
|---|---|
| Mode 11 (unchanged values marked), mode 12 (small steps as bytes) | **SETTLED 2026-12-03: a decode-speed trade of the fast profile, kept and labelled** (free 4-core server, five real fine-tunes, `research/finish/results/m1112_result.txt`). On the two light fine-tunes the fast profile is 2.4-3.1 points of raw larger than without these modes (0.0936 against 0.0701, 0.1163 against 0.0857: +34-36 % of a small file) and decodes 2.2-2.6x faster (893 against 349 and 756 against 338 MB/s on one thread), encodes 2.1-2.3x faster; the larger file loads sooner from any storage faster than 13-34 MB/s. On the three heavier fine-tunes the files are equal to 0.01 MB. A tolerance gate was built and measured and is no compromise: "a byte form only if at most 3 / 10 / 25 % larger than the delta coder's block" gives the size AND the speed of "no byte forms"; 50 % gives the shipped file. The 0.0666 of version 0.2.9 was the fast profile falling back to the compact coder's blocks on that model, at the compact coder's speed (339 MB/s). Bound: a byte-form block costs at most about 2.3 bits a value. Size first = profile `compact` (0.0626 / 0.0786, not changed by these modes); storage-aware = profile `auto`; the fast profile's blocks without the byte forms = profile `2`. Still open (speed, not size): when the byte forms are tried and rejected the fast profile encodes slower (smol-sft-test 319 against 652 MB/s; the Instruct fine-tunes -10 %). |
| Mode 13 decode cost | 10-19% slower than mode 0; per-symbol tables recovered 1.11-1.25x; on light fine-tune data compact decode 952 -> 296 MB/s |
| Optimizer-rule prediction | **zero gain on dense large-scale pretraining** (Deep Ignorance 6.9B: prediction never chosen) while it costs +7-24% load and +20-31% save. **MEASURED 2026-12-03 where it matters: a click model with 2.3 M embedding rows (Criteo), three seeds** - whole Adam checkpoint delta 23.3 / 29.1 / 47.4 -> 7.2 / 11.6 / 32.7 % of raw at 1 / 10 / 100 steps (-69 / -60 / -31 %), AdamW 28.2 / 36.0 / 54.3 -> 7.4 / 11.6 / 32.8 % (-74 / -68 / -40 %), SparseAdam -5 / -1 / -0.3 %, Adagrad 0; save +19-69 %, load +4-82 % (`research/finish/PREDICTION_recsys.md`). Keep it per tensor by measurement: it is worth most on embedding tables trained with dense Adam / AdamW |
| Exact lazy optimizer state (untouched values as a function of last change + steps) | real only where gradients are exactly zero: input embeddings 94.8-99.8%, other tensors 0.4-5.3%, ~1% of state in a multi-billion model. Value is in recommender-style sparse tables - never measured there |

## 3. MISSING: non-harmful findings not yet in the package

In rough order of value.

| Mechanism | Measured / computed | Why it matters |
|---|---|---|
| **The reference held ENCODED in memory** (Sofi's own in-training idea) | computed | today the reference is either a raw clone in RAM (1.0x of the checkpoint) or a raw memory-mapped file on disk (`_DiskRef`: 0.02x RAM but 1.0x of disk). Encoded in RAM would be ~0.3-0.45x RAM and no disk, at the cost of decoding the reference inside every save (our decode 1.3-3.5 GB/s on 4 threads -> ~30-60 s per save for an 84 GB checkpoint). The buyer is a single machine with no spare disk, which is exactly where `ref_dir` does not help. **This was missing from this list until 2026-12-01 - which is why it never reached a plan.** |
| **Integer-residual mode against a decoded reference** | computed | The GGUF repo mode ships without it, so this is no longer a gate - it is now the way to cut what is left. The real run shows the **block law is the dominant cost** of every quant it understands (Q5_K_M: codes 0.53, law 7.11; Q4_0: codes 0.50, law 6.33; Q6_K: codes 0.00, law 5.24), exactly as round 60b computed. Also needed for fork 2's rounded checkpoints (~1.4 bits/weight/change) and to beat lzma on integer tensors (its bar: 22.4 / 44.4 / 80.9 / 26.1 / 3.7%). |
| **The GGUF block law coded against the reference's own law** | **BUILT and measured 2026-12-01** | ggml's own searches run on the reference, only the difference kept, and the scales re-derived against the file's own d where d was mispredicted. On real Hub files (Qwen3-ASR-1.7B, against the same files in run 3): Q4_K_M 8.99 -> 1.71%, Q5_K_M 5.98 -> 0.01%, Q8_0 4.83 -> 1.49%, Q6_K 6.59 -> 3.10% of their size |
| **A parser that accepts `Q4_0_4_4 / _4_8 / _8_8` and models IQ3_S** | **BUILT 2026-12-01** (deinterleave / interleave + an IQ3_S predictor, tested); the three repacked types are predicted like the Q4_0 they hold |
| **"float = whole number x step" front end** (sao, ERA5, SDSS) | measured, -40..-72% | **IN the package since 2026-12-01 (`mlcodec.rules`)**: on the real ARCO-ERA5 fields 25.66 -> 11.43, 18.14 -> 10.57, 16.73 -> 9.88, 14.41 -> 6.42 bits a value (-41..-56% vs the archive, -25..-28% vs xz on three of four), every field exact. The 1.4-3.6 bits still between that and the study's own figure are the integer back end, not the front end |
| **Counter / shared-window rate recovery** (monitoring) | measured, -27.6% vs pcodec | same family; one exporter only, needs a second data set |
| Front-end detectors from the industry study: decimal grid, level table, masks | measured across 16 data types | these are what made EEG -19%, robot logs -72%, time series 6/6 |
| Raw-plane skew check | **BUILT 2026-12-03 for 16-bit data, branch `finish` only (block form 14, kind 0; a format addition waiting for the author's word)**: a half-precision file of bfloat16 weights 84.8 -> 67.3 % of raw in both profiles on a server; fast-profile decode 0.61x of the form it replaces, compact 1.18-1.29x; ordinary weights unchanged (`research/finish/FORM14.md`) | the 32-bit cases (k = 8, 4, 0 kept bits in float32) are not covered |
| GGUF block law via llama.cpp's own `make_qkx2_quants` on the reference | **BUILT** (`src_c/ggufq.c` `make_qkx2`, `gq_lawpred` / `gq_lawpred2`, `_lawfull`, `gq_lawcond` / `gq_lawcond2`) | with codes at 0.08 bits the law is 86% of what is left |
| Whole-value dictionary for int8 x scale | not built | int8 data has only 255 distinct values; current kind-4 dictionary is for low halves |
| Per-tensor affine a*v + b for optimizer state | **measured 2026-12-03, closed**: larger than the plain delta in total on every kind and gap (click-model MLP and Pythia-70m); its only gain, 0.5-1.4 % on Pythia's embedding weights, is weight decay, which the rules already model (`research/finish/PREDICTION_recsys.md`) | moved to OUT in substance |
| Tier-D placement planner (raw byte resident, only coded exponent uploaded) | measured on a prototype: 1.6-2.1x less added time than offload at batch 1 | not found published; dies for generation vs llama.cpp, may live for prefill-heavy work |
| GPU decode of the real format | prototype only (not fdl4): 52-66 GB/s interleaved | our shipped layout gives ~1 GB/s on a card: needs a start-offset index or a GPU profile |
| ULPack's remaining refinement-bit edge | **measured 2026-12-03 against our reimplementation of ULPack on the same runners**: its sizes land 0.0016-0.0027 under the paper's on all six rows; our compact profile is smaller on five rows (0.15-1.79 points) and larger on Pythia-70m by 0.09 points; it decodes 2.6-3.1x slower than our compact profile (`research/finish/PREDICTION_ulpack.md`) | the Pythia row is the one place left |
| Long-gap closed-form replay (>256 steps), K search without a step counter | not built | |
| Learned channel graph | measured: helps related sensors, HURT on monitoring and on Alibaba traces | keep as an opt-in per data type, never default |

## 4. OUT: measured worse or no gain, deliberately excluded

| Tried | Result |
|---|---|
| Low-rank part + lossless residual for fine-tunes | best case -0.3 pt, worse elsewhere; energy captured does not become bits |
| Chained GGUF reference (Q4 against Q6 instead of the finest) | 0.23 vs 0.08 bits/code - always reference the finest |
| Predicting the GGUF block law from min/max of the reference | 16.1% vs 12.9% - llama.cpp's law is a weighted search, not min/max |
| Layer difference / XOR of the residual stack (activations) | 1.40x vs 1.49x plain - the difference carries as much entropy as the value |
| Channel / token context for activations | 0.05-0.44 bits; channel-major coding +0.0-1.1% |
| Order-1 model on tokenised data | worse than order-0 (a 150k alphabet never fills); xz -9 wins anyway |
| Exponent given neighbours (left / above / row+column class) | 0.02-0.26 points |
| CPU entropy decoding inside the placement mix | never enters the best mix (2-5 GB/s vs 50+ on the card) |
| Her motion models for checkpoints (shared directions, row x col, two references) | <1% at the spacings tested |
| Small steps as bytes / unchanged-values marking, as a SIZE claim | no size gain (see PARTLY above) |
| Fused decode + matmul on the GPU | works, beats DFloat11 on one card (6.8 vs 10.9 ms), but NWC / MINE / Glyd are faster: no novelty, no edge |

## 5. What "one package with all of it" requires

1. **Integer-residual mode.** Unlocks the largest computed number we have (GGUF repos) and the lossy-checkpoint
   format fork 2 asked for. Nothing else unlocks two directions at once.
2. **Move the rule detectors in.** `sao2.py`, `metrics2.py`, the ERA5 step finder and the industry-study
   detectors are the same principle as the package's own prediction rules, but they are not in the package.
   One front end: try each detector on a sample, keep the rule in the block header, code the residual.
3. **Settle modes 11 / 12.** Settled 2026-12-03 by measurement on a server: kept as a labelled decode-speed trade of the fast profile (section 2); a tolerance gate was measured and rejected.
4. **Keep every rule gated by a measurement, not by a name.** The optimizer rule is worth 6 points on a small
   fine-tune and exactly nothing on dense 6.9B pretraining, while costing save and load time.

---

## 6. Every measured win, by data type

Written 2026-12-01 because this list kept being dropped from summaries: the answer to "what does it give" must be
read from here, never composed from a conversation. All rows bit- or byte-exact round trip, against the best tool
of that domain (not against a generic coder), unless the row says otherwise.

### Model tensors and training

| Data | Ours | Best other | Source |
|---|---|---|---|
| bf16 safetensors, single file (8 files 0.7-3.1 GB) | 65.07-66.39% | ZipNN 65.48-66.62; **HF Xet BG4-LZ4 84.54-86.81**; zstd -19 74.55-76.25 | round 58b |
| fp32 against the previous checkpoint | 76.9% | ZipNN 79.2% | round 12 |
| fp32 single file, no reference | 83.15% | ZipNN 83.16% (a tie) | round 12; mislabelled as 76.9 vs 79.2 until 2026-12-02 |
| Consecutive checkpoints, ULPack's own Table 2 (6 rows) | 0.5504 / 0.5126 / 0.3221 / 0.4095 / 0.7820 / 0.5994 | ULPack (paper) 0.5705 / 0.5267 / 0.3255 / 0.4167 / 0.7920 / 0.6012; ULPack, our reimplementation, same runners 0.5683 / 0.5245 / 0.3236 / 0.4147 / 0.7904 / **0.5985**; FM-Delta measured 0.6129 / 0.5679 / 0.3677 / 0.4660 / 0.8116 / 0.6412 (= published) | round 43; `research/finish/PREDICTION_ulpack.md`, `PREDICTION_fmdelta.md` |
| True fp32 pretraining, OLMo-2 7B, 1000 steps | 76.7% (10k steps 81.3%; late 1B stage 57-59%) | ZipNN 79.2 / single 83.2 (late 64-66) | ckpt servers |
| 16-bit values stored as 32-bit, 1000 steps | 25.6-30.1% | ZipNN 31.6-35.1%, single ~42% | ckpt servers |
| Fine-tune against its base, bf16 | median ~24%, best 6.7% | ZipNN 54.4-54.9% (two-model round-9 result) | rounds 36, 45 |
| Qwen2.5-7B fine-tunes (6) | median 35.1% | - | round 49 |
| Adam moments alone | m 60.3%, v 60.8% | ZipNN 64.1 / 62.6 | round 27 |
| Fine-tuned weights alone | 70.75% | ZipNN 72.84% | wrapper kind 4 |
| Exact per-step checkpoint | 1.08-1.16 B/param | plain delta 6.3-7.2 | `research/finish/results/replay_shipped_results.txt` |
| MoE experts against the dense base | 37.1%; base + whole MoE = 2.23 base models | as published 3.34 | MoE run |
| GGUF quant against the finest quant | 12.6-14.5% of its size | Xet gets 0 of this (chunk dedup only) | round 59b |
| GGUF quant against the repo's F16 + imatrix | 0.3-1.1% of the file (Q8_0 = 0) | - | round 63b |
| Versions resident on one card | 12.5-78.6 % of a full copy for fine-tunes related to their base (median 27.4 %; light 15.6-27.4 %, Instruct-type 58.2-58.7 %); 12.6 / 26.0 / 58.4 % measured with the kernel on an L4; switch 7.9-9.7 ms vs 58.7 | - | `mlcodec.versions`, `research/finish/results/versions_sizes.txt` |
| Compact-state training | 4 B/param instead of 12; peak 26.4 -> 9.5 GB; 7B full fine-tune in 18.2 GB | 8/4-bit Adam shipped | fork 2 |
| Lossy checkpoint for resume | 2.4x smaller for ~5 steps of 800 | - | g1 |
| Memory held between saves | 0.02x of the checkpoint (`ref_dir`) | torch.save 0; our old writer 2.08x | round 47 |
| Speed, fp32 delta, 4 threads | 1699 / 3480 MB/s | ZipNN 608 / 1228 | round 12 |
| Speed, tensor identical to its reference | 17 / 15 GB/s | ZipNN 0.8 / 1.2 | round 37 |

### Other data types (the dcx family: same principle, separate codecs)

| Data | Ours | Best other | Note |
|---|---|---|---|
| Robot joint logs | **-72%** vs shipped Parquet | -18/-30% vs pcodec | industry study |
| ARCO-ERA5 weather float32 | **-56..-72%** vs stored | -30..-58% vs pcodec | one variable = 203 TB raw |
| SDSS astronomy floats | **-60%** | - | by inverting the calibration |
| Silesia `sao` | 2.11 MB | OpenZL trained 3.52, pcodec 3.85, xz -9e 4.43 | **-40%**, one file only |
| Server monitoring rates | 5.67 bits/value | pcodec 7.84 (**-27.6%**), zstd -19 7.61, Parquet-zstd 9.35, Prometheus XOR 31.4 | Alibaba trace only -3.5% |
| EEG, 23 channels | **-19%** vs FLAC | - | industry study |
| Brain probe, 385 channels | 4.229 b/s | FLAC-12 4.469 (**-5.4%**), JPEG-XL 4.331, TTA 4.405, IBL mtscomp 5.899 (**-28%**) | channel graph |
| BC7 game textures, 72 files | 58.6% plain / 46.2% RDO | tuned xz 67.75 / 50.9 (**-13.5% / -9.2%**) | decode 0.3 MB/s: speed bar fails ~300x |
| RealSense depth | **-12.8%** vs JPEG-XL | 45x faster than it | equality-first coder |
| CT abdomen | **-11.7%** | - | chest fails |
| Microphone arrays, quiet | -16% / -7% | - | loud ~0 (noise floor) |
| VFX half-float | -5..-7% vs best EXR | - | |
| Astronomy 16-bit | -5.5% vs FITS | - | |
| Time series, 6 sets | 6/6 vs the deployed coder | vs pcodec only the channel graph wins | decimal/grid front end |
| Audio, 16 songs (FFmpeg codec) | 16/16 beat WavPack | **-1.90%** vs WavPack, **-3.39%** vs FLAC; Monkey's extra high beats us by 0.77% | 166x real time 1 thread, 795x all cores (WavPack 241/1461, FLAC 1112/4445) |
| Audio stems / multitrack | 4-stem set **-8.2%** vs WavPack, **-10.1%** vs FLAC; drums -9.1% | - | repeat stage, cost gate |
| Mix linked to its stems | 65.5 MB | FLAC of 5 files 78.6 MB (**-17%**) | |
| Video, 9 Xiph clips | faster than x264 ultrafast on 9/9 Intel, 7/9 AMD, bit-exact | x264 ultrafast files 24-27% BIGGER | decode 6.2-8.4x our v2 at -0.5..-1.6% |

### Measured losses (quote these too)

Fibre seismic DAS: WavPack float 22.41 b/s beats ours 23.75. Ambisonics: ties FLAC. Music mixtures: lost to FLAC
first, after the predictor work -1.7..-1.9% vs WavPack. Hyperspectral +2% (noise floor). Camera RAW -1.5% vs
JPEG-XL (not worth it). Kinect v1: fails. Aerial LiDAR: 13-19% under LAZ estimated, weak business. Tokenised
text: xz -9 wins. CT chest: fails.

---

## 7. Conclusions, and what each closed direction still gives us

Written 2026-12-01 after Sofi: closing a direction was being recorded as discarding it, instead of taking the
usable part out. Every row here is "what we now do differently", not "what failed".

### A closed direction is a measurement we keep using

| Closed | What stays usable |
|---|---|
| Activations, lossless (~1.5x) | **The output of an activation function or a norm is recomputed bit-exactly from its input: 0 bits.** That is a general package ability - store inputs, mark derivable tensors as recomputable - and it is why `qkv_in` needs no coder at all. Closed was *entropy coding* of activations, not this. |
| KV cache, lossless | bf16 is 67% where fp16 is 85.7%: **the dtype decides whether anything is compressible**, so a KV store that will be kept should be bf16. The one untried factor is a different reference (KV of a fine-tune vs base KV of the same prefix, est. 30-50%) - unrun for lack of a named buyer, not refuted. |
| Tokenised training data | xz -9 gives 24.8% where our float path gives 61%: **applying float machinery to id streams is a defect, not a tie.** The package should detect an id stream and hand it to a generic coder. Order-1 was worse than order-0 because a 150k alphabet never fills. |
| Fused decode + matmul on the GPU | The layout numbers stay: 32 interleaved streams per stretch so a warp reads neighbouring bytes gives 52-66 GB/s, the naive layout 13-18, **our shipped format ~1 GB/s on a card**. So: closed as a product, kept as the format requirement for any future GPU profile. |
| CPU+GPU placement for generation | Dead against llama.cpp at batch 1 because it computes offloaded layers on the CPU. **Alive for prefill-heavy work (~2x) **, and tier D (raw byte resident, only the coded exponent uploaded) is still not found published. Scoped, not dropped. |
| Optimizer rule on dense pretraining | The reason is usable: in steady pretraining v sits near its stationary value, so v x beta2^K is farther from the new v than v itself. **The rule must be chosen per tensor by measurement** (the coder already tries and rejects it), and it stays worth ~6 points on fine-tunes and sparse embeddings. |
| Low-rank part + exact residual | **Energy captured does not become bits**: the residual's cost is in the low mantissa bits. This single rule screens out a whole family of "approximate + exact correction" ideas cheaply - it already killed the activations fp8-predictor idea on paper. |
| Single bf16 file (~65%) | A floor worth quoting to a buyer: nobody beats it by more than 1-2%, so **the money is in relations between files**, not in a better single-file coder. |
| GGUF single file (4-6 points) | That closure is what redirected the work to the cross-quant finding, worth 10-20x more. Closure as navigation. |
| Modes 11 / 12 (no size gain) | They are a decode-speed trade, and `auto` already weighs bytes against decode nanoseconds. Keep them labelled as speed, never as size. Measured 2026-12-03: +2.4-3.1 points of raw for 2.2-2.6x decode on light fine-tunes, nothing on heavy ones (`research/finish/results/m1112_result.txt`). |
| Her motion models for checkpoints (<1%) | They proved checkpoint deltas are dominated by **step distance, not structure** - which is why the step-distance table (1 step 58%, 10 steps 63%, 1000 steps 73%, 10000 steps 77%) is the thing to quote to a trainer. |

### Findings that belong with them, measured and easy to drop from a summary

- **The rule generalises across optimizers** (torch 2.5.1 survey, toy embedding model): "changed values were multiplied
  by one number" holds for AdamW weights (93% of values), SGD and RMSprop momentum (77%), Adamax exp_inf (100%),
  Adadelta, ASGD, Adafactor row_var. Toy gains at 10 steps: AdamW weights 36.3 -> 6.8%, SGD momentum 39.4 -> 13.5%,
  Adamax 28.6 -> 0.02%, RMSprop 33.7 -> 0.5%, ASGD 16.9 -> 1.5%. Nothing for Adagrad, amsgrad max, Rprop, or Adam
  with coupled weight decay (gradient non-zero everywhere).
- **Mode 13 (sign flip + magnitude difference) is the entire size gain since 0.2.9** (0.6-6%); the ablation showed
  the other new forms add nothing in compact.
- **With GGUF codes at 0.08 bits, the block law is 86% of what is left.** llama.cpp's own `make_qkx2_quants` is
  re-run on the reference and only the difference kept (`gq_lawpred2`, `laws="predict"`; `laws="fast"` uses the search
  starting point); the law itself is coded against the reference's own law.
- **Exact replay: K>1 saves nothing with the exact recipe**, but it rescues a mismatched kernel (K=16 within 4%).
- **Zero mantissa bits are still paid for**: rounding to 16 / 8 / 4 / 0 kept bits loses 4 / 2 / 3 / 7 bits per value
  today, because the raw plane is stored raw. One raw-plane skew check fixes all four.
- **A float16 fine-tune of a bf16 base** (84.85% alone, 19.3% once cast): **already handled** - the file and
  checkpoint paths cast the reference to the target's float type and record it (`ref_cast`, round 37). Corrected
  2026-12-01: this note had said the package still must do it, which was read from a note written before the fix.
  What remains is only the one-tensor `compress(a, ref=...)` API, which still requires the same dtype on both sides.
- **Tied embeddings have nothing untouched** (the output layer gives every row a gradient), so the lazy-state idea
  never applies to them.
- **Published fp32 fine-tunes of a bf16 base**: 52-67% of the fp32 file, while the bf16-served form is 48-254 MB -
  the low 16 bits are noise that serving throws away.
- Closest published philosophy to our rule recovery: **Brevis** (arXiv 2608.02162), program synthesis per checkpoint
  tensor, 0.72% better than ZipNN - far weaker than our rule gains, same idea family.

### The four sentences that matter

1. **One discovery, proved in many places:** find the rule that made the numbers, store the rule and the residual.
2. **Where no rule exists every coder lands in the same place** (~65% for bf16 weights, ~1.5x for activations and KV),
   so there the answer is a second related file - or nothing.
3. **A rule is kept per tensor by measurement, never by its name:** the same rule is worth 6 points on a fine-tune
   and exactly zero on dense pretraining.
4. **Closed means scoped, not discarded:** every closure above left either a package ability, a format requirement,
   or a screening rule that saves the next experiment.

Format is not frozen; the patent question is open. Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md).
