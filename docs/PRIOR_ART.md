# Prior art and what the project claims as new

This historical comparison records the scope of the original claims. For a reproducible comparison, see the [benchmark guide](../benchmarks/README.md).

Historical evidence paths refer to the [v0.2.12 archive](https://github.com/sofffik/mlcodec/tree/v0.2.12), including [research](https://github.com/sofffik/mlcodec/tree/v0.2.12/research), [benchmark outputs](https://github.com/sofffik/mlcodec/tree/v0.2.12/benchmarks/results) and [discrepancy notes](https://github.com/sofffik/mlcodec/blob/v0.2.12/docs/DISCREPANCIES.md).

For each mechanism: what is known elsewhere, and what the repository's own documents claim as new.

**How to read this file.**

- I did not search the literature for this document. Statements about other systems are taken from the
  repository's documents and are attributed to them (`STATUS.md`, `FINDINGS.md`, `paper/mlcodec.tex`, source
  comments). Statements about textbook algorithms (rANS, package-merge, LOCO-I, FLAC-style predictors, zigzag) are
  general knowledge and marked "(general)".
- A novelty claim appears here only if a repository document makes it. Each is marked **claimed in <document>,
  not verified here**. Absence of a claim in the last column means the repository's documents make none.
- The paper draft's bibliography still has `\todo{author list}` for most entries; identifiers below are as the
  draft gives them and were not checked.

## 1. Summary table

| Mechanism (MATH.md section) | Known elsewhere | Claimed as new by the repository |
|---|---|---|
| Ordered-integer view of floats (2) | Standard in float compression (general): fpzip maps floats to integers and predicts; FM-Delta "maps floats to same-width integers, subtracts the base"; ULPack "codes rank distances (ordered-integer residuals)" (`paper/mlcodec.tex:48-49`) | Nothing. `FINDINGS.md:43`: mode 0 "= ULPack's base coder (independently arrived at)" |
| Zigzag (2, 15) | Folding signed to unsigned integers is standard (general; e.g. in Protocol Buffers varints, JPEG-LS error mapping) | Nothing |
| Bit-length symbol, exponent context, raw low bits (4.1-4.3) | ULPack: "a symbol of bit length and two further bits, in contexts from the reference exponent, with static interleaved rANS" (`paper/mlcodec.tex:49`). FM-Delta: range-codes "the sign of the difference and the position of its leading one with an adaptive model; the remaining bits are raw" (`paper/mlcodec.tex:48`) | Nothing for the base coder (`paper/mlcodec.tex:33`: "Our base coder follows the construction of ULPack") |
| Sign flag + magnitude difference + two bits (mode 13; 4.5) | ULPack Appendix G "evaluates differencing magnitudes and coding the sign transition separately, estimates a 0.13-1.41 % reduction, and does not adopt it" (`paper/mlcodec.tex:49`) | The joint symbol measured in a full coder: "the whole size gain since 0.2.9 (0.6-6 %)"; "our joint symbol pays far more on far pairs". **Claimed in FINDINGS.md:44 and paper/mlcodec.tex:35, not verified here** |
| Exponent coded, sign and mantissa raw (SINGLE; 4.4) | ZipNN "groups exponent bytes and entropy-codes them"; DFloat11, ZipServ, ENEC "entropy-code exponents ... at about 70 % of the bfloat16 size" (`paper/mlcodec.tex:50,54`) | Nothing. `STATUS.md` section 4: "Every good coder lands near 65 % of raw" |
| Narrowing float32 that holds 16-bit values (2.4) | "known elsewhere: pcodec FloatQuant, ZipNN" (`FINDINGS.md:31`); "detecting 16-bit values carried in float32 is known ... and is included only for completeness" (`paper/mlcodec.tex:39`) | Nothing |
| Zero bitmap (5.1) | "zero bitmask known (BitSnap)" (`FINDINGS.md:45`); BitSnap "stores a packed bitmask of changed entries plus the changed values" (`paper/mlcodec.tex:50`) | Nothing |
| Mixed-width wrapper (5.2) | Not discussed in the documents | Nothing |
| Low halves from a dictionary (5.3) and the weight-decay explanation | pcodec "finds ... quantised low bits and dictionaries" (`paper/mlcodec.tex:107`) | "not found published" (`FINDINGS.md:46`); "small, not found published" (`STATUS.md:57`); "None of them replays floating-point multiplications of a training rule" (`paper/mlcodec.tex:107`). **Claimed in STATUS.md and FINDINGS.md, not verified here** |
| "Same" / "changed" / "small" passes (5.4-5.5) | BitSnap's changed-entry bitmask (as above); LMC "byte-groups snapshot differences with block Huffman coding and run-length coding" (`paper/mlcodec.tex:50`) | Listed as contributed block forms (`paper/mlcodec.tex:36`). The documents also say they give no size gain: "They buy decode speed in fast, not size" (`FINDINGS.md:61`) |
| Per-block profile choice by a load-time model (6) | "These systems choose a codec by data statistics or by stored size; none models load time" (`paper/mlcodec.tex:51`) | The per-block choice by a model of load time (`paper/mlcodec.tex:38`). **Claimed in paper/mlcodec.tex, not verified here** |
| rANS (7) | Asymmetric numeral systems: J. Duda (`paper/mlcodec.tex:244` cites arXiv:0902.0271). Word-wise renormalisation, a reciprocal instead of a division, and interleaving several states over one stream are established implementation techniques for rANS (general) | Nothing |
| Length-limited prefix codes (8) | Package-merge: Larmore and Hirschberg (`src_c/fdl4.c:168`). Multi-symbol decode tables and several interleaved bit streams are standard in fast Huffman decoders (general; `PERFORMANCE.md:43-44` names zstd's 4X1 / 4X2 decoders) | Nothing |
| Block checksum (9) | Multiply-and-fold of 64x64 to 128 bits is the primitive of published non-cryptographic hashes; the constants in `src_c/fdl4.c:249-250` coincide with the published primes of xxHash64 (first five) and constants of wyhash (last three). This is my observation; the repository's documents do not discuss the hash's origin | Nothing |
| Reference of another float type (2.5) | Not discussed as prior art | Listed as a contribution (`paper/mlcodec.tex:40`). **Claimed in paper/mlcodec.tex, not verified here** |
| Optimizer-state prediction (10) | nvCOMP reaches "about 1.06-1.11x on Adam moments"; ExCP and other checkpoint compressors that treat moments are lossy (`paper/mlcodec.tex:57`) | "We found no lossless method that predicts moments from the previous checkpoint" (`paper/mlcodec.tex:57`). **Claimed in paper/mlcodec.tex, not verified here** |
| Rules read off the data: "changed values were multiplied by one number" (10.4) | pcodec "finds multiples of a common base (without an additive offset)"; ALP "recovers decimal origins of doubles"; MPEG-4 ALS "codes float audio with an approximate common multiplier"; Brevis "searches, per checkpoint tensor, for a small program ... that rebuilds it" (`paper/mlcodec.tex:107`); Brevis is "closest published philosophy ... 0.72 % better than ZipNN" (`FINDINGS.md:224-225`) | "None of them replays floating-point multiplications of a training rule" (`paper/mlcodec.tex:107`). **Claimed in paper/mlcodec.tex, not verified here** |
| Exact replay of the optimizer step (11) | Deterministic replay / "re-execute and correct" is a general idea. `STATUS.md:52` names TierCheck as a published replay that "states theirs is not" bit-exact | "replay not found published as bit-exact" (`STATUS.md:52`). **Claimed in STATUS.md, not verified here** |
| Whole-number rules: float = reference + n x step (12) | pcodec (multiples of a common base, no offset), ALP, MPEG-4 ALS as above; OpenZL (trained) and pcodec are the baselines of the study (`mlcodec/rules.py:8-14`, `FINDINGS.md:22-25`) | No sentence claims the method as new. The documents claim results against those baselines ("-40 %" on `sao`, etc.), whose evidence is outside this repository (RESULTS.md rows 58-61) |
| LOCO-I median predictor (12.5 note, 15.3) | LOCO-I / JPEG-LS median edge detector (general; named in `src_c/fdli.c:10` and `mlcodec/rules.py:290`) | Nothing |
| GGUF repo mode (13) | Hugging Face Xet "deduplicates identical chunks only" (`STATUS.md:108-110`); ZipLLM / BitX "combines tensor-level deduplication across a hub with XOR deltas and zstd"; TensorDex "adds similarity sketches to pick a base per tensor" (`paper/mlcodec.tex:50`). The scale searches are transcriptions of ggml's own (`src_c/ggufq.c:469,520,550`) | No sentence says "new" or "not found published" for the repo mode. The documents claim measured sizes against a Xet emulation and zstd (RESULTS.md rows 47-52) |
| Versions ladder on a GPU (14) | "ZipServ and ENEC use fixed-width codes with in-order fallback or overflow buffers, the closest relatives of the on-GPU version format" (`paper/mlcodec.tex:54`) | "a format for keeping many fine-tunes of one base on one GPU without a decoder, rebuilt bit-exactly with plain tensor arithmetic" is listed as a contribution (`paper/mlcodec.tex:41`). **Claimed in paper/mlcodec.tex, not verified here** |
| Integer coder (15): $(1-L)^{k}$ predictors, tokens, contexts | Fixed polynomial predictors of orders 0-4 are the "fixed" predictors of lossless audio coders such as Shorten and FLAC (general). "Bit length plus a few bits below the leading one, rest raw" is the bucketed-integer scheme used by several modern coders (general), and of ULPack's symbol (`paper/mlcodec.tex:49`). pcodec is the baseline in `cost_model.log` | Nothing. Built in commit `abd076b`; `STATUS.md:116-119` still lists it as open work |
| Tied tensors stored once | ZipLLM / BitX tensor-level deduplication (`paper/mlcodec.tex:50`) is the hub-scale relative | Nothing |
| Speed against ULPack | ULPack "at 39-43 MB/s per thread" (`paper/mlcodec.tex:49`), no public code | "9-16x faster per thread than the figures reported for ULPack (measured on different machines)" (`paper/mlcodec.tex:42`); "~6-10x" (`STATUS.md:50`). **Claimed, not verified here; the two documents disagree (DISCREPANCIES.md 1.5)** |

## 2. Directions the documents themselves mark as not new

| Direction | What the documents say |
|---|---|
| Single-file lossless weight coding | "nearly exhausted ... the best ones differ by 1-2 %" (`STATUS.md:104-106`) |
| Compact-state training (bf16 weights with stochastic rounding, low-bit Adam) | "8/4-bit Adam already shipped (torchao, Unsloth)"; "works; neighbouring products exist" (`STATUS.md:56`) |
| Fused decode + matmul on a GPU | "not new: NWC, MINE, Glyd are faster" (`STATUS.md:95`) |
| Activations, lossless | "= LCT-style exponent coding" (`STATUS.md:88`) |
| KV cache | lossy 4-bit KV (KIVI) "gives 4x and is accepted" (`STATUS.md:90`) |
| Tokenised training data | "only an LLM in the loop wins (ts_zip / LLMZip)" (`STATUS.md:91`) |
| Generic back ends | lzma / xz and zstd are used as baselines throughout and as the back end of the GGUF container (`mlcodec/gguf_repo.py:89-91,406`) |

## 3. Claims marked "not found published" that are not in the package

| Item | Document |
|---|---|
| Tier-D placement (raw byte resident, only the coded exponent uploaded) | `FINDINGS.md:83,194`: "not found published". **Claimed in FINDINGS.md, not verified here.** Not part of the package |

## 4. Related systems named in the paper draft

For orientation only; descriptions are the draft's (`paper/mlcodec.tex:45-64`, bibliography `:226-249`).

- Lossless against a reference: FM-Delta (NeurIPS 2024), ULPack (arXiv:2610.14184), ZipNN (arXiv:2411.05239),
  ZipLLM / BitX (arXiv:2505.06252), TensorDex (SOSP 2026), LMC (arXiv:2505.09810), BitSnap (arXiv:2511.12376).
- Lossless single model, GPU / NPU decode: DFloat11 (arXiv:2504.11651), ZipServ (arXiv:2603.17435), ENEC
  (arXiv:2604.03298).
- Lossy checkpoint and delta compression: ExCP, Check-N-Run, DeltaZip, D2-MoE, DeRS.
- Scientific floats and numeric columns: fpzip, pcodec (arXiv:2502.06112), ALP (SIGMOD 2024), MPEG-4 ALS.
- Rule synthesis per tensor: Brevis (arXiv:2608.02162).
- Entropy coding: rANS (Duda, arXiv:0902.0271).

## 5. What a reviewer should check before any novelty statement is published

1. The four "not found published" / "we found no" statements (dictionary of low halves with the weight-decay
   explanation; lossless prediction of moments; bit-exact replay; the load-time model) rest on searches whose
   queries and dates are not recorded in the repository.
2. `FINDINGS.md:43` and `paper/mlcodec.tex:33,49` describe ULPack's symbol differently (DISCREPANCIES.md 2.9);
   whether mode 0 equals ULPack's base coder depends on which is right.
3. `STATUS.md:7` and `FINDINGS.md:237` say the patent question is open and advise talking to a patent attorney
   before publication. This document gives no opinion on that.
