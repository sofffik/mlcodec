# Run 4 (session t4gguf3): the predicted block law and the new reference choice, same 11 repos as run 3

Written before the run, 2026-12-01 18:40. Run 3 (`out_gguf2/`) is the baseline: same script, same survey, same repos,
the only differences are (a) the block law stored as a difference from llama.cpp's own search on the reference,
(b) the reference variant chosen by what it can serve instead of by its own content.

## What must hold, or the change is wrong

- **Every file rebuilt sha256-exact, all 11 repos.** The law prediction runs on both sides, so a single mismatch
  means the search is not deterministic across the two passes (or the canonical law integers do not invert). That is
  the gate: a wrong size is a disappointment, a wrong file is a defect.
- No repo may come out LARGER than in run 3. The law residual is kept only when it beats the law bytes, and the
  reference choice minimises an estimate, so a loss means the estimate is miscalibrated.

## Numbers I expect (run 3 -> run 4)

Per file, where an F16/BF16 reference exists and the uploader used no importance matrix:

| file | run 3 | predicted |
|---|---|---|
| qwen2.5-1.5b q6_k | 4.96 % | 1.0-2.0 % |
| qwen2.5-1.5b q5_k_m | 5.99 % | 1.2-2.2 % |
| qwen2.5-1.5b q4_k_m | 6.71 % | 1.5-2.5 % |
| qwen2.5-1.5b q4_0 | 7.33 % | 0.5-1.5 % (its law is one fp16 from the max, predicted exactly in the local test) |
| qwen2.5-1.5b q8_0 | 5.01 % | 2.0-3.5 % (codes 1.30 stay, law 3.71 -> ~1) |
| qwen2.5-1.5b q2_k | 14.68 % | 4-7 % |
| qwen2.5-1.5b q3_k_m | 8.98 % | 3-6 % |

Repo totals move much less, because the F16 reference itself is most of what is stored:

| repo | run 3 | predicted | why |
|---|---|---|---|
| Qwen/Qwen2.5-1.5B-Instruct-GGUF | 24.65 % | 20-22 % | the F16 is 19.6 points of the 24.65 and cannot shrink |
| openbmb/MiniCPM5-2B-GGUF | 48.94 % | 45-48 % | the F16 is 45.8 points of it |
| ccore/Qwen3.5-4B-3D-Coder | 94.13 % | 60-70 % | reference choice: the Q8_0 instead of the BF16 projector |
| HauhauCS/Gemma4-12B-QAT | 95.32 % | 55-80 % | same cause, Q4_0 weights |
| peculiar-ragdoll/Sharp-Spark-X2.5-4B | 81.86 % | 50-80 % | composition unknown to me |
| turintech/gemma-4-E2B-it-Artemis | 59.10 % | 45-59 % | |
| prism-ml/Ternary-Bonsai-2-9B | 82.14 % | unchanged | TQ1_0 / TQ2_0 have no predictor at all |
| handy-computer/Qwen3-ASR-1.7B | 21.05 % | 18-21 % | |
| CompendiumLabs/bge-large-en-v1.5 | 23.50 % | 20-23 % | |

Share of law fields predicted exactly: 90-99 % for a repo with an F16 reference and no imatrix (the local test on
synthetic data gave 93.6-100 %), 50-80 % for an imatrix repo (the search is then weighted by the matrix we do not
have), and 55-70 % where the reference is a Q8_0 rather than a float file.

Pack speed: 1.5-3x slower on K-quant files (the search is 15-36 trial scales per sub-block of 32 values, in C).
If it is more than 5x slower, the search needs a cheaper first guess.

## What each outcome changes

- Law exact for no-imatrix repos but poor (>50 % of the law bytes left) for imatrix ones -> next step is the
  importance matrix in the search, or K>1-style chaining; the fallback already protects the size.
- Law poor everywhere -> drop the prediction (nothing is lost but the pack time) and the remaining 86 % of a quant's
  cost is simply not reachable from the reference.
- A repo larger than in run 3 -> the reference estimate (0.70 / 0.95 / 0.05 / 0.13 and the fineness guard) is wrong;
  measure the four constants on these repos and refit.
