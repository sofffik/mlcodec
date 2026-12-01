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
