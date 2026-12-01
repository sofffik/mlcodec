# Checkpoints "like video": does the previous checkpoint predict the next one? (started 2026-11-23 21:05)

Folder `C:\tmp\industry\checkpoints\` (scripts in `src\`, figures in `fig\`, raw outputs in `out\`).
Question from Sofi: model checkpoints must be stored losslessly and each differs a little from the one before, "exactly like
video", so coding a checkpoint from the previous one(s) should beat coding each file alone by a lot. The coordinator had said
"weak fit: the low mantissa bits look random". This file settles it with measured bytes; every result is bit-exact
(decoded and compared) unless it is explicitly labelled an entropy estimate.

## Gates (written before any test)
- **G1 (her claim)**: checkpoint coded from the previous one is >= 20% smaller than the best single-file method (ZipNN single).
- **G2 (new value)**: her best method is >= 10% smaller than the best existing delta method (XOR / integer delta + ZipNN, FM-Delta style).
  Added 21:20 after the web check: a 6-week-old preprint (ULPack, below) is a stronger existing delta method, so G2 is
  reported twice: against the gate as written, and against a ULPack-style coder re-implemented here.
- Scenarios: late consecutive, early consecutive, far apart, fine-tune family, optimizer state.

## Prior art check (web, 2026-11-23). [V] = read today, [M] = from memory
| Work | What it does | Published numbers | Tag |
|---|---|---|---|
| ZipNN (arXiv 2411.05239, IBM/MIT/BU 2024) | split float bytes (exponent byte apart), Huffman per byte group, skip incompressible groups; has a delta mode = XOR with the other file, then the same | abstract: "often saves 33%, sometimes over 50%", "over 17% better than vanilla compression" on e.g. Llama 3; notes that deltas between consecutive epochs compress better, proposes periodic bases | [V] abstract; ~83% of size on clean fp32 and ~66% on bf16 is [M], and my own run of the library on Gaussian fp32 gave 83.1% |
| FM-Delta (Ning et al., NeurIPS 2024) | fine-tune vs base: map both to same-width integers, integer delta, entropy-code (leading zero count + bits) | abstract: storage "reduced by ~50% on average"; 10 GPT-NeoX-20B fine-tunes 423 GB -> 205 GB | [V] abstract/slides; method detail [M] |
| LMC (Waddington & Constantinescu, arXiv 2505.09810, 2025) | byte grouping + Huffman + incremental delta for LLM training snapshots | 2.78 GiB/s compress, 3.76 GiB/s decompress on 16 cores; no ratios in abstract | [V] abstract |
| Heilper & Singer (Intel, arXiv 2508.19263, 2025) | exponent/mantissa separation for FP8/FP4, delta checkpoints, K/V caches | BF16 "up to 62%", FP8 83% | [V] abstract |
| Kim & Belyaev (arXiv 2506.12000, 2025) | prediction + context modelling + arithmetic coding of weights AND optimizer state with previous checkpoint as context, but with pruning/quantisation: near-lossless, not lossless | no numbers in abstract | [V] abstract |
| **ULPack (A. S. Ashok, Waterloo, arXiv 2610.14184, 9 Oct 2026)** | ordered-integer residual vs the previous checkpoint, zigzag; codes bit length conditioned on the **reference weight's exponent**, 2 refinement bits, raw tail; static rANS tables per tensor | compressed/payload: BLOOM 1k-step bf16 0.326 (FM-Delta 0.368, ZipNN 0.448, XOR+zstd19 0.413); Pythia-70m fp16 100k->101k 0.601 (0.641 / 0.679 / 0.686); MultiBERTs fp32 20k-step 0.792 (0.812 / 0.810 / 0.817). Margins over best baseline 2.2-11.5%. 43 MB/s enc, 39 MB/s dec single thread. Their negative results: previous residual as context ~0 after exponent conditioning; both-sides ("anchor+bridge") +0.7-0.8% WORSE; momentum predictor +2.4% WORSE; sign-flip handling 0.1-1.4%. **Not tested by them: optimizer state, graphs over fine-tune families, scaling the reference, LoRA.** No code released. | [V] HTML full text (via summariser) |
| Hugging Face Xet | content-defined chunk dedup (~64 KB chunks) | - | [M] |

Consequence: "previous checkpoint as reference" is established prior art (ZipNN delta, FM-Delta, LMC, ULPack) and so is my planned
"exponent of the reference as context" (ULPack). What is still open, and where her ideas can add new value: optimizer state,
learned scaling of the reference (weight decay), contexts from the optimizer state, graph choice of reference in fine-tune
families, checkpoint spacing.

## Predictions written before the first measurement (21:22)
Reasoning: single fp32 costs ~26.6 bits (23 random mantissa bits + ~2.6 exponent + 1 sign). With a reference, cost ~
log2(|w - w_ref| / ulp(w)) + ~2 bits.
| Scenario | Prediction | Reason |
|---|---|---|
| Single file, fp32 | zstd-19 ~92-93% of raw, xz ~92%, ZipNN ~83-85% | mantissa random |
| Late consecutive (Pythia-14m, 1000 steps, lr 1e-4, decay 0.1) | plain delta ~19 bits/weight, 25-30% under ZipNN single: **G1 pass** | Adam moves an active weight ~lr*sqrt(1000) = 3e-3; weights ~0.05; relative change 2^-4 |
| same, scaled reference a*w_prev | another 5-15% on embedding tables | rare-token rows only shrink by weight decay (~1% per 1000 steps, far above 1 ulp), a constant factor predicts that |
| Early consecutive (steps 1000-3000, lr at peak 1e-3) | 12-18% under ZipNN: **G1 borderline fail** | relative change 2^-1..2^-2; only exponent, sign, 1-2 mantissa bits predicted |
| Far apart (72k vs 143k) | <= 10%: **G1 fail** | only exponent and sign survive |
| Fine-tunes | light fine-tunes (bert-tiny tasks) ~30% (pass); heavy (sentence-transformers, 1B pairs) ~15-20% (borderline) | size of drift |
| Optimizer state, 1000 steps apart, beta=(0.9, 0.95) | first moment ~0-5% from its past, second moment ~10-15% (scale only): **G1 fail from own past**; but coding m given v of the same checkpoint and w given m should add | memory of m is 10 steps, of v 20 steps |
| Optimizer state, own toy run, 1-10 steps apart, beta2 0.999 | large (>40%) | v changes 0.1% per step; w(t+1) is a function of w(t), m, v |
| Two previous checkpoints (learned a, b) | ~0 at 1000-step spacing (ULPack: worse), positive at 1-10 steps (momentum 0.9) | noise gain of extrapolation |
| Both-sides (dyadic) | ~0 for a random walk: saves 0.5 bit on the middle frame, costs 0.5 bit on the anchor | |
| G2 vs XOR+ZipNN / FM-Delta style | 6-12%: borderline | exponent context + adaptive coder ~1.5 bits of ~19 |
| G2 vs ULPack style | only where scaling / optimizer state / graph add: uncertain | |
