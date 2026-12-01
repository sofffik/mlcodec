m = "C:/Users/Sofi Budman/.claude/projects/C--Users-Sofi-Budman/memory/mlcodec-package-state.md"; t = open(m, encoding="utf-8").read()
add = """
## PRIOR ART CHECK: fused decode + multiply on the GPU is NOT new (2026-11-26, verified on the primary pages by a helper)
- Sofi asked "check whether this was looked for". Answer: yes, several times in 2026, and their kernels are reported FASTER than mine.
- **NWC** (github.com/parda21/NWC, Apache-2.0, v0.9.1 2026-09-19): lossless bf16 at 68.5-69.5%, fused CUDA matvec decoding in registers, "no decompressed weight ever touches memory" at batch 1; one warp per 8x512 block, each lane its own bit stream, per-lane length byte + warp prefix sum; exponent coded as frequency rank in unary; self-reported 1.17-1.55x FASTER than cuBLAS on RTX 4070 (kernel), Qwen3-4B 45 -> 55 tok/s. Batched/prefill falls back to decode + cuBLAS.
- **MINE** (arXiv 2611.09424, ETH Zurich, 6 Nov 2026): tabled-ANS coder on the GPU, fused mvm kernel for batch 1, vLLM plugin.
- **Glyd PR #1** (merged 2026-09-25): Huffman exponents, fused one-token product, 1.29-1.47x the bf16 matvec time on 7B matrices.
- **ZipServ / ZipGEMM** (arXiv 2603.17435, ASPLOS'26): fixed-length format decoded into Tensor Core registers, up to 2.21x over cuBLAS (kernel).
- Also: "Approaching Shannon Bound..." (arXiv 2606.15789, ANS inside the GEMM pipeline), Cloudflare "Unweight" (2026), QMoE (2023). Older root: Willcock & Lumsdaine 2006, merged decompression / matrix-vector for sparse matrices, patent US8775495 (filed 2007, listed as lapsed 2022 for unpaid fees).
- Interleaving several coders into one stream in decode order: Giesen 2014 (arXiv 1402.3392, abstract: any entropy coder, GPUs). **Active Intel patents** on interleaved variable-bitrate / Huffman streams for GPU decode: US12299940 (priority 2021-08), US12223682 (priority 2021-03) - claims not read; a point for the patent attorney if a product ever uses this layout.
- My own fused kernel: x1.6-2.2 SLOWER than plain on the 4050; theirs claim faster than cuBLAS on comparable cards. Not reproduced by me.
- **LESSON (cost: ~half a day of GPU prototyping before the search):** run the prior-art search BEFORE building, as soon as an idea has a name ("fused decode matvec", "compressed GEMV"). Sofi's "the solution can be new" is a hypothesis to check first, not a go-ahead to build first.
- NOT searched yet (so no novelty claim either way): exact replay of optimizer steps for checkpoint deltas, zero / mixed-width wrappers, low-halves dictionary, lossless fine-tune deltas held on the GPU next to a shared base.
"""
if "PRIOR ART CHECK: fused decode + multiply" not in t:
    open(m, "a", encoding="utf-8", newline="\n").write("\n" + add.lstrip("\n"))
print("appended")
