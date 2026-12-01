m = "C:/Users/Sofi Budman/.claude/projects/C--Users-Sofi-Budman/memory/mlcodec-package-state.md"; t = open(m, encoding="utf-8").read()
add = """
## Weights compressed in memory, decoded on the fly: first GPU measurement (2026-11-26, LAPTOP RTX 4050 6 GB + i5-12450HX, fork session)
- Script `C:\\tmp\\ckpt-pub\\fork\\gpu_onfly.py`, output `gpu_onfly_result.txt` next to it. GPT-shaped model filled with real 16-bit weight values (tiled), half precision on the GPU; three ways: resident / streamed plain per block / streamed compressed (mlcodec 0.2.10 fast, CPU decode, then upload). Medians of 5. Laptop has only ~3 GB free RAM, so 0.25-0.4 B parameters; ratios, not absolute times, are the result.
- **What the codec itself saves:** CPU memory where the weights wait: 35% for bfloat16, only 16% for float16. Peak GPU memory drops 0.62 -> 0.21 GB (width 1024 x 16 blocks) from STREAMING, not from the codec.
- **Cost, slowdown vs resident** (bfloat16, 1024x16 / 2048x6): 1 sequence of 16 tokens: plain streaming x7-15, compressed x33-48. 8x512 tokens: plain x1.7, compressed x2.9-4.0. 32x512 tokens: plain x1.1-1.2, compressed x1.7. Decoding adds 0.10-0.29 s per pass for 0.5-0.8 GB; in-situ CPU decode 1.7-2.2 GB/s on 1 thread, 2.2-4.7 GB/s on 8 (many small tensors thread badly).
- **Budget for a GPU-side decoder** (<=10% over resident on this GPU): 14-19 GB/s at 16k tokens per pass, 58-74 GB/s at 4k, 300-1500 GB/s for one short sequence. Our CPU decoder is 3-30x short of the large-batch budget and hopeless for interactive generation. No GPU decoder exists in our code; nothing about one is measured.
- My prediction before the run was too optimistic at large batch (said compressed +45% at 4k tokens; measured x2.9-4.0): I sized it on a 1.4 B model and a slower forward.
- numpy has no bfloat16: `mlcodec.decompress(blob, "bfloat16", shape)` returns a torch bf16 tensor; compress takes `mlcodec.as_bf16(int16_array)`; dtype is passed as a STRING ("float16"), not np.float16.
"""
if "first GPU measurement (2026-11-26" not in t:
    open(m, "a", encoding="utf-8", newline="\n").write("\n" + add.lstrip("\n"))
print("appended")
