# Teacher-logit storage for distillation - predictions written BEFORE any run (2026-12-01)

Setup: teacher Qwen2.5-1.5B (vocabulary 151,936), student Qwen2.5-0.5B (same tokenizer), wikitext-103 text,
sequences of 1024 tokens. Stats over ~10M teacher tokens; students distilled for 2M tokens, 2 seeds per arm, evaluated on
held-out text as KL(teacher || student) and next-token cross-entropy.

## A point made before measuring
Per-token KL of a stored code is NOT a prediction problem: the encoder sees the full teacher distribution, so it can
compute the exact KL of its own reconstruction at encode time, for any scheme (top-k included). The open question is the
law from stored-target KL to STUDENT damage. That is what this run tests.

## Predictions
1. Lossless full distribution (bf16 logits, our codec): ~1.4-1.6x, i.e. 190-220 KB/token on the vocabulary axis;
   position axis (transposed) a little better, 1.5-1.8x, because each vocabulary entry has a stable per-token bias.
   Either way ~1000x the top-32 baseline (192 B raw). The peer's prediction "lossless beats top-32 on bytes" FAILS by
   about three orders of magnitude: 151,936 values at any 2-4 bits cannot fit in 192 B.
2. top-32 bf16, renormalised: mean tail mass outside the top 32 is 3-10 % for a 1.5B model on wikitext, so
   KL(code || teacher) = -log(mass) ~ 0.03-0.1 nats/token.
3. Ours lossy (entries with p >= tau, sqrt(p) quantised with step q, indices gap-coded, the rest a uniform tail that keeps
   the missing mass): at the same bytes as top-32 (raw 192 B), KL(teacher || code) 3-10x lower than top-32 with the same
   uniform tail. The head-rounding part of the KL follows 2 * n_head * q^2 / 12 (Hellinger) within +-30 %.
4. Student law: the student's extra held-out KL to the teacher, relative to the lossless arm, is about the KL of its
   stored targets (alpha ~ 1) for systematic errors (truncation, flattened tail), and well below it (alpha < 0.3) for the
   head-rounding noise, because the student cannot fit noise that changes from token to token. This law is the weak link;
   if alpha differs by more than x3 from these values the law is wrong.
5. Seed noise of the student's held-out KL: ~0.002-0.005 nats; top-32's damage should clear it, ours at equal bytes may not.

## What changes with the result
- If ours beats top-32 on KL at equal bytes AND the student shows it: a concrete product claim (storage format for KD
  caches with a stated damage). If the student does not show it: the bytes-to-KL gain is real but worthless for training.
- If alpha ~ 1 holds across codings: "student damage = stored KL" is the stated-in-advance law; check prior art for it.
