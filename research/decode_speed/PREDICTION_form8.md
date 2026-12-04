# Prediction: where form 8 (bf16 delta, planes) spends its decode time (written before the run, 2026-12-04)

Form 8 decodes a block in three passes: (1) the prefix codes of the high plane over the whole block (8 streams,
multi-symbol table), (2) per chunk of 4096 values the raw low bits from one serial bit stream (k bits a value, k chosen
by the reference's exponent), (3) escapes from a side stream, then undiff (SSE2) against the reference. Build
`-DFDL4_PROF` times each pass inside one decode (measurement only).

Run: phase job, jobs "bf16", "smollm2,qwen", "fine-tune" (three runners), SmolLM2-360M and Qwen2.5-0.5B
Instruct-vs-base pairs. ZipNN one call a tensor on the same arrays.

Predicted (laptop, synthetic pair: codes 0.15, raw bits 0.54, escapes 0.11, undiff 0.13):
- raw bits 0.40-0.60 of decode time, codes 0.15-0.30, undiff 0.10-0.20, escapes < 0.10 on both real pairs;
- ZipNN faster than ours on both pairs on AMD (1.1-1.4x), as in run 47144428088 for SmolLM2.
What changes with the result: if raw bits >= 0.40, the next change is an AVX2 raw-bit reader (positions by prefix sum
of the lengths, which depend on the reference only; gathers of 32-bit words), same idea that gave form 2 its 1.08-1.31x.
If codes dominate, the work goes to pl_get_codes instead.

## Outcome

Run 47309398833 (raw: `results/form8a/`), three runners: Intel Xeon 6975P-C, Intel Xeon Platinum 8370C, AMD EPYC
9V45. Every decode equal to its input. Blocks: SmolLM2 8:339 0:7, Qwen 8:454 0:18.

| CPU | pair | codes | raw bits | escapes | undiff | ours MB/s | ZipNN a tensor | ours / ZipNN |
|---|---|---|---|---|---|---|---|---|
| Xeon 6975P-C | SmolLM2 | 0.133 | 0.589 | 0.061 | 0.109 | 941 | 899 | 1.05 |
| Xeon 6975P-C | Qwen | 0.128 | 0.562 | 0.061 | 0.107 | 935 | 805 | 1.16 |
| Xeon 8370C | SmolLM2 | 0.146 | 0.560 | 0.063 | 0.122 | 838 | 814 | 1.03 |
| Xeon 8370C | Qwen | 0.137 | 0.538 | 0.062 | 0.117 | 816 | 737 | 1.11 |
| EPYC 9V45 | SmolLM2 | 0.157 | 0.584 | 0.082 | 0.102 | 1227 | 1642 | 0.75 |
| EPYC 9V45 | Qwen | 0.143 | 0.567 | 0.081 | 0.099 | 1191 | 1310 | 0.91 |

- raw bits 0.40-0.60: held (0.54-0.59 on all six rows); codes 0.15-0.30: held at the low edge / just under
  (0.128-0.157); undiff 0.10-0.20: held (0.099-0.122, one row 0.001 under); escapes < 0.10: held (0.06-0.08).
- ZipNN faster on AMD: held on the one AMD (1.34x SmolLM2, 1.10x Qwen); on both Intel CPUs ours is faster (1.03-1.16x).
Decision by the rule above: raw bits >= 0.40, so the next change is the AVX2 raw-bit reader.
