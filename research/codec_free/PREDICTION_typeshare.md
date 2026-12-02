# Which quantisation types hold the Hub's GGUF bytes? (written 2026-12-03 00:25, before the run)

Why: the second reference-search pass gave 43 % and 79 % for two files whose reference scored 0.99 and 0.91.
Measured cause (job `cover`): the coder predicts only part of those files. Swift IQ3_S: 73.5 % of its bytes are in
types the coder predicts (the rest IQ3_XXS, IQ2_S); Underdog IQ2-mix: 33.7 % (IQ2_XXS, IQ2_S, IQ2_XS, IQ1_M are not
predicted); the 1.2 TB deepseek file: 19.0 % (55 % of it is an int8 type of a fork, 25.5 % IQ2_XXS).
So the reach of the whole repo mode depends on a number nobody has measured here: the share of the Hub's GGUF bytes
by quantisation type. This run measures it on the survey's 300 most-downloaded GGUF repositories (66.7 TB), reading
only file headers (range requests): 20 jobs, 15 repositories each, up to 40 files a repository.

Predictions (share of the tensor bytes read)
1. Types the coder predicts today (floats, Q8_0, Q6_K, Q5_K, Q4_K, Q3_K, Q2_K, Q4_0, Q4_1, Q5_0, Q5_1, IQ3_S,
   IQ4_NL, IQ4_XS, the interleaved 31-33): 85-93 % of the bytes.
2. The codebook types not predicted (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, TQ*): 5-12 % together;
   IQ2_XXS + IQ3_XXS the largest two.
3. Fork-specific and unknown type ids: 1-4 %, concentrated in a few very large repositories.
4. Group D (no float file, no Q8) is the group with the lowest predictable share: 55-80 %.
Decision: a codebook type holding more than 2 % of the bytes is worth predicting (the method is the one already built
for IQ3_S: nearest codebook entry given the block's scale); under 1 % it is not. The group D estimate is then redone
from measured coverage instead of from scores.
