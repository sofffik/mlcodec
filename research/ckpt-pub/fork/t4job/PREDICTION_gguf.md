# GGUF repo mode v0 - prediction BEFORE the first real run (2026-12-01)

Built: mlcodec/gguf_repo.py (branch gguf). One reference per repo (the finest file: F16/BF16, else Q8_0), coded with
mlcodec; every other file stored as: its non-tensor bytes (lzma), identical tensors as links, and for Q8_0/Q4_K/Q5_K/Q6_K
tensors the block law bytes as is + the integer codes as residuals against a prediction
pred = clip(rint((ref - b) / a)), where a, b come from the file's OWN dequant formula (dequantise the block with all
codes 0 and all codes 1). Other tensor types: lzma. Rebuild is byte-identical (checked by sha256 per file).

Reasoning: llama.cpp writes the final codes as nearest_int((x + m*dmin) / (d*sc)) with the ALREADY quantised law
(quantize_row_q4_K / q6_K / q8_0 recompute L after rounding the scales). So with the F16 as reference, codes are almost
exactly the prediction, whatever imatrix chose the law; only the law bytes remain.

Predicted, F16 reference (law share of a block): Q8_0 ~6-7 % of its size (2 of 34 bytes), Q6_K ~9-10 % (18 of 210),
Q4_K tensors ~11-12 % (16 of 144), Q5_K ~10 % (16 of 176); a Q4_K_M file ~10-12 % (its Q6_K tensors linked or ~9 %).
Residual codes: >= 99 % exactly 0. Reference (F16) ~65-70 % of its size with mlcodec (round 58b on bf16; fp16 has 3
more mantissa bits -> maybe 80-85 %). Q8_0 reference instead of F16: 12.6-14.5 % (round 59b).
Q2_K / Q3_K / IQ types: stored by lzma only, ~90-95 % - their share decides the repo total.

Decision: quants <= 12 % with an F16 reference -> next step is the law (port llama.cpp's scale search, target ~1 %)
and a C path for speed. Quants > 20 % -> find which field costs before anything else.

## Run 1 result (measured, Colab, Qwen2.5-0.5B-Instruct-GGUF, 9 files 5.37 GB, every file sha256-exact)
Q8_0 file 0.98 %, Q6_K 2.99 %, Q3_K_M 4.50 % of their size (predicted 6-10 %: better); repo 37.79 % because Q4_0/Q5_0/
Q5_1/Q2_K/Q3_K/IQ4_NL tensors went to plain zstd (Qwen's 896-wide rows fall back to legacy types). pack 23 MB/s,
rebuild 95 MB/s (Python). No-F16 run crashed: reference scoring picked q2_k (F32 norms share beat Q8_0) -> fixed.
Open: why the Q8_0 law costs only 0.74 % of the file (raw fp16 d = 5.9 %): linked tensors are now reported.

## Run 2 prediction (before the run), legacy + IQ4 types added, F16 reference
Q4_0 / Q5_0 / Q5_1 / IQ4_NL / Q2_K / Q3_K codes >= 99 % exact (llama.cpp picks nearest code under the stored law; IQ4
is nearest in its table); each Qwen quant 1-6 % of its size; Qwen repo ~17-22 % total (the F16 at ~66 % of 1.27 GB is
most of it). bartowski Llama-3.2-1B: IQ2/IQ3 types still plain -> repo 25-35 %.
