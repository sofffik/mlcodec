# Round 57 predictions (written 2026-11-29 before running)
Test 1, % of raw (bf16 safetensors): ours fast ~66.6 / compact ~65.8, ZipNN ~67.3, zstd -19 ~78-80, BG4-LZ4 (Xet, 64 KiB CDC chunks,
best scheme per chunk) ~86-90 (LZ4 finds few matches in grouped exponent bytes and does not entropy-code them).
GGUF: BG4-LZ4 ~97-99, zstd -19 ~94-97, ours without a GGUF mode ~98-99 (only F16/F32 tensors coded; blocks stored as is).
GGUF-aware mode (fields split, order-0 entropy estimate): Q8_0 files ~85-90% of raw (int8 weights ~6.5-7 bits),
Q4_K/Q5_K ~92-96%. At Xet scale (~7.8 PB in the two largest GGUF repos) that is ~0.3-0.6 PB vs BG4-LZ4.
Test 2: rank-64 share of delta energy: official Instruct fine-tunes ~15-30%, short community SFT ~20-45%; median < 50%
-> idea 2 closes for most; the lossless test runs only where rank 64 reaches 50%.
