# Predictions written before the T4 run (2026-11-29)

## K > 1 replay (Pythia-160m, torch fused AdamW on T4, bf16 gradients)
- Gradient: ~1.0-1.1 bytes/param per step, the same for every K (K gradients are stored either way).
- Exact recipe (adamw_fused32 on torch 2.14): correction ~0 at K = 1, 4, 16 (100% exact values at every chain end),
  so bytes/param per step = gradient for every K. K > 1 saves nothing measurable; it only makes restore replay K steps.
- Mismatched recipe (adamw_fused, the double-moment one; ~50% of m exact per step on torch 2.14): K = 1 correction
  ~0.4-0.5 B/param per step. Errors compound over K steps (w drifts, m and v forget at beta1 / beta2), so the correction
  per checkpoint grows, ~1.5-2.5 B/param at K = 16, but per step it falls to ~0.1-0.15. Exact values at the chain end drop well below 50%.
- Decision it changes: if the exact recipe already gives ~0, K > 1 is only worth it for kernels we cannot match.

## Planner on Qwen2.5-7B, T4 (from laptop numbers: upload 10-13 GB/s, decode 57.8 GB/s on RTX 4050)
- T4 guesses: pinned upload ~11 GB/s (PCIe 3 x16), decode ~70 GB/s (320 GB/s memory), fp16 compute 1x1 ~50 ms
  (weights read once), 1x512 ~300 ms.
- 14.1 GB offloadable. Ordinary offload with overlap at 25% card: ~10.6 GB uploaded -> ~0.95 s per pass at 1 and at
  512 tokens. Planner (mostly D + C): ~6.9 GB uploaded -> ~0.65 s. So ~1.4-1.6x faster at 25-40%.
- At 80%: ordinary ~0.26 s; planner can hold nearly everything coded on the card -> ~0.15-0.2 s at 1 token (1.3-1.7x),
  and at 512 tokens everything converges to compute + decode (~0.3-0.5 s), gain <= 1.2x.
- Staging counted: ~1-1.4 GB with overlap for ordinary offload (two layers of 0.47 GB + one matrix); less for coded tiers.
- All runs bit-exact. Cost model within ~10% of measured at 1 token.

## llama.cpp comparison (written 2026-11-29 before running; Qwen2.5-7B, T4, caps 6 / 8 GB incl. KV + staging)
- llama.cpp F16: 6 GB -> ~11/29 layers on the card, ~9 GB computed on the CPU (4 cores, ~15-25 GB/s): generation
  ~1.5-2 tok/s; 8 GB ~2-2.5 tok/s. Prefill ~300-500 tok/s (big batches copy CPU weights to the card).
- Q8_0 (8.1 GB): 6 GB ~6-8 tok/s, 8 GB ~12-18 tok/s; prefill ~800-1200.
- Q4_K_M (4.7 GB, fits): generation ~25-35 tok/s, prefill ~1000-1500.
- Ours (exact, planner): 6 GB ~2.5 tok/s, 8 GB ~3.5-4.5 tok/s; prefill ~600-900 tok/s. Perplexity = llama F16 within ~0.01.
- Perplexity: Q8_0 +0.1-0.3 %, Q4_K_M +2-5 % over F16.
- Verdict expected: we beat exact llama.cpp F16 by ~1.5-2x in generation, lose to Q8 ~2-4x and to Q4 ~8x.
