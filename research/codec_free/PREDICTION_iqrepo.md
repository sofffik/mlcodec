# Codebook quant types on whole real files: this build against the build before it (written 2026-12-03 02:35, before the run)

Built since the probe: sign codes + rank codes for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, and IQ3_S coded the same way
(commit 8b61668, local). Measured so far only on fixtures: 8192 blocks of four attention tensors a type, laptop.
This run: whole files, free 4-core server, the same files packed by the build before (c1cc689) and by this one,
every file rebuilt and compared by sha256.

Case 0 - unsloth/Qwen3.5-0.8B-GGUF: BF16 + UD-IQ2_XXS + UD-IQ2_M + UD-IQ3_XXS + UD-Q2_K_XL + IQ4_XS (float seat).
Case 1 - mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-i1-GGUF: i1-Q6_K + i1-IQ2_XS + i1-IQ2_XXS +
         i1-IQ2_S + i1-IQ3_XXS. No float file in the repository: the seat is the Q6_K file. One of the survey's
         group D repositories; the first real IQ2_XS.
Case 2 - the same repository: i1-Q6_K + i1-IQ2_M + i1-IQ3_XS + i1-IQ3_S + i1-IQ1_M.

Predictions
1. Case 0, cost of the codebook tensors as a share of their own size: IQ2_XXS 17-20 %, IQ3_XXS 11-14 %, IQ2_S 12-15 %,
   IQ3_S 10-13 % (the fixtures gave 18.5 / 12.3 / 13.8 / 10.7).
   Whole files: UD-IQ2_XXS from 35-45 % to 9-14 %; UD-IQ2_M from 38-48 % to 9-14 %; UD-IQ3_XXS from 45-55 % to
   9-14 %; UD-Q2_K_XL falls 1.5-3 points (6 % of it is IQ3_S); IQ4_XS file unchanged within 0.05 point.
2. Case 1, seat Q6_K instead of a float: the reference carries Q6_K's rounding, small against a 2-bit step. Cost of
   the codebook tensors 16-28 % of their size; files from 90-98 % to 18-32 %. IQ2_XS behaves like IQ2_XXS (+-3 points).
3. Case 2: the IQ1_M file stays above 85 % (IQ1_M is not predicted); IQ3_S and the mixed IQ2_M / IQ3_XS files fall
   to 15-30 %.
4. Speed on the 4-core server, whole pack of the case: 15-45 MB/s; rebuild 20-60 MB/s (the K-type files of the
   night's earlier runs: 100-180 MB/s). The codebook types are 2-5 times slower than the K-types.
5. Every file rebuilt byte-identical (sha256), in all three cases.
Decision: all of 5 and the falls of 1-2 -> push to `dev`. If case 1 lands above 40 % the seat matters more than I
think and the next step is the upstream float as an outside reference; if IQ1_M holds more than a fifth of case 2's
remaining bytes, IQ1_M / IQ1_S are the next types.
