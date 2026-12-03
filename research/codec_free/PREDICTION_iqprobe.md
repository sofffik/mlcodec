# Can the codebook quant types be predicted from the float weights? (written 2026-12-03 01:15, before the probe)

The type-share survey (299 repositories, 57 TB of tensor bytes; `typeshare_results/SUMMARY.txt`): the coder predicts
78.7 % of the Hub's GGUF bytes today (I predicted 85-93 %: too high). Not predicted: codebook types 12.7 %
(IQ2_XXS 4.71, IQ3_XXS 3.10, IQ2_S 2.60, IQ2_XS 0.93, IQ1_M 0.70, IQ1_S 0.67) and other types 8.6 % (MXFP4 2.92, type id
43 2.13, I8 1.27, type id 42 0.71, NVFP4 0.67). By the rule written before the survey, IQ2_XXS, IQ3_XXS, IQ2_S and
MXFP4 are worth predicting (13.3 % of the bytes together).
Before any C code: a probe in numpy on a real repository (unsloth/Qwen3.5-0.8B-GGUF: BF16 file + UD-IQ2_XXS and
UD-IQ3_XXS files, importance-matrix quants like nearly every file of these types on the Hub). Given the block's own
scales, the sign pattern is predicted from the float signs (with the parity flip) and the codebook entry as the nearest.

Predictions
- sign patterns exact: 90-98 % (signs are data; only the parity flip can be guessed wrong).
- codebook indices exact: IQ3_XXS (4 weights an entry) 55-75 %; IQ2_XXS (8 weights an entry) 30-55 % - the quantiser
  picks entries with an importance-weighted search we do not have, and at 2 bits a weight many entries are near-ties.
- estimated cost: IQ3_XXS 45-65 % of its size, IQ2_XXS 60-80 %. So these types fall from ~98 % to about 60 %, not to
  the 5-10 % of the K-types: a gain of roughly 3 points of the Hub's bytes for IQ2_XXS + IQ3_XXS together.
Decision: estimated cost under 60 % for a type -> build it in C (the search for the nearest entry is the method
already used for IQ3_S). Above 80 % -> not worth it; the type stays stored.

## OUTCOME of the probe (2026-12-03 01:20, laptop, 8192 blocks a tensor, four tensors a type; unsloth/Qwen3.5-0.8B-GGUF)
IQ3_XXS: sign patterns exact 96.1-96.8 %, codebook indices exact 90.8-91.3 %, estimated cost 17.0-17.8 % of the type's size.
IQ2_XXS: sign patterns exact 96.1-96.9 %, codebook indices exact 81.2-81.8 %, estimated cost 24.6-25.5 %.
Both far better than predicted (45-65 % and 60-80 %). I assumed the importance-weighted search would move most
entries away from the nearest one; it does so for 9 % (IQ3_XXS) and 18 % (IQ2_XXS) of them only.
The estimate stores the block's scales as they are (48 bits a block: a third of the estimated cost); predicting them
too would lower it further. Limits: one model, attention tensors only, importance-matrix quants; an estimate from
hit rates, not a coded size.
Decision, by the rule written before: both under 60 % -> build them in C. IQ2_XXS + IQ3_XXS = 7.8 % of the Hub's GGUF
bytes, today stored at ~98 %.

## Second probe, before the C code: is a missed entry near? (written 2026-12-03 01:40, before the run)
The estimate above pays the whole index field (8-10 bits) for every missed entry. If the true entry is usually among
the few nearest ones, its RANK in the list of nearest entries is a much cheaper code. Real fixtures now on the laptop
(`C:\tmp\iqdata`, 8192 blocks x 4 tensors a type, same repository; IQ2_S and IQ3_S added).
Predictions
- the true entry is among the 4 nearest for >= 97 % (IQ3_XXS) and >= 93 % (IQ2_XXS, IQ2_S) of the groups;
- cost of an index as the entropy of its rank (16 candidates + escape): IQ3_XXS 0.9 -> 0.6 bits, IQ2_XXS 2.2 -> 1.3 bits;
- a table from the rounded lattice point to its 16 nearest entries (the fast way, no search over the whole codebook)
  holds the true entry for >= 97 % of the groups and loses under 0.1 bit an index against the exact ranking;
- IQ2_S (1024 entries): index exact 70-80 %, signs (explicit, no parity) exact 99 %+ per weight.
Decision: rank code if it saves more than 10 % of the estimated cost; the table size K = the smallest with a loss
under 0.05 bit an index.

## Third probe: the 1-bit codebook types IQ1_S and IQ1_M (written 2026-12-03 02:18, before the run)
Fixtures from mradermacher/Qwen2.5-Coder-0.5B-Instruct-i1-GGUF, 8192 blocks x 4 feed-forward tensors a type; the
reference is the Q6_K file of the same repository (no float there). Rows are signed (-1, 0, 1 for 8 weights, 2048
rows), a shift of +-1/8 a sub-block (IQ1_S) or a group (IQ1_M), a 3-bit multiplier.
Predictions: nearest row exact 55-75 % (the quantiser of these types sorts the weights and searches partitions with
importance weights - further from "nearest" than the 2-bit types); the stored row among the 4 nearest 90 %+;
cost of an index as a rank 1.5-2.5 bits against 11; the shift bit guessed from the reference 60-75 %.
Estimated cost of the type 25-40 % of its size. Decision: under 50 % and IQ1 a fifth of what remains -> build.

(Clock times of the sections written after 01:45 on 2026-12-03 were first put in by guess and ran hours ahead; corrected at 02:35 from the run and commit times. The order - prediction, then run - is as written.)
