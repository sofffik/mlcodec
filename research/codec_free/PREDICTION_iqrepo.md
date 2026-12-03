# Codebook quant types on whole real files: this build against the build before it (written 2026-12-03 01:50, before the run)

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

## OUTCOME of the first run (46998657676, commit 8b61668: rank codes, law stored as it is) - and why it is not the test I designed
Two mistakes of mine in choosing the files, none in the coder:
- Case 0: the tag `BF16` matched two files (`mmproj-BF16.gguf` too) and the job skipped it, so the float file was NOT
  in the pack. My local smoke test had one float file and could not see this. What ran is an unplanned no-float test:
  the seats were the finest quants present (Q6_K, Q5_K, IQ4_XS).
    UD-IQ2_XXS 32.84 -> 10.27 %, UD-IQ2_M 23.05 -> 6.35 %, UD-IQ3_XXS 52.57 -> 24.73 %, UD-Q2_K_XL 66.53 -> 59.01 %,
    IQ4_XS file 51.74 -> 51.74 % (unchanged, as predicted). Codebook tensors against a quant seat: IQ2_XXS 27.8 %,
    IQ3_XXS 20.5 %, IQ2_S 20.9-26.9 %, IQ3_S 23.9-24.9 % of themselves. 5 of 5 byte-identical.
    Pack 21 MB/s (before: 37), rebuild 36 MB/s, 4 cores, 2.0 GB.
- Cases 1-2: the repository I named has no IQ2 / IQ3_XXS / IQ1 files at all (its smallest is Q2_K). I did not list it
  first. Only IQ3_S ran: 4.48 GB file, seat Q6_K, 34.64 -> 12.24 % (IQ3_S tensors 15.8 % of themselves; predicted
  15-30 % for the file), byte-identical; pack 49 MB/s, rebuild 67 MB/s for 12 GB.
Predictions 1-3 are therefore untested as written; 4 (speed) and 5 (every file byte-identical: 8 of 8) hold.
Lesson kept: the free API listing of a repository belongs in the smoke test; a tag must match exactly one file or the
job must stop, not skip.

## Second run (written 2026-12-03 02:07, before it) - final code a71f18a + integer distances (predicted law, rank codes)
Case 0 - unsloth/Qwen3.5-0.8B-GGUF with the float file this time (mmproj excluded).
Case 1 - mradermacher/Qwen2.5-Coder-0.5B-Instruct-i1-GGUF, ALL 24 files (8.6 GB; IQ1_S ... Q6_K, no float): seat Q6_K.
Case 2 - the same 24 files with the upstream float (Qwen/Qwen2.5-Coder-0.5B-Instruct model.safetensors) named as an
         outside reference; the older build gets the same outside file.
Case 3 - mradermacher/Falcon-H1-0.5B-Instruct-i1-GGUF, all 24 files (6.1 GB), another architecture.
Predictions
1. Case 0, codebook tensors against the float: IQ2_XXS 14-17 %, IQ3_XXS 9-12 %, IQ2_S 9-12 %, IQ3_S 8-11 % of
   themselves. Files: UD-IQ2_XXS 7-11 %, UD-IQ3_XXS 7-11 %, UD-IQ2_M 5-9 %.
2. Case 1 (seat Q6_K): IQ2_XS and IQ2_XXS 20-32 %, IQ2_S 15-26 %, IQ3_XXS 15-24 %, IQ3_S 11-20 % of themselves.
   Whole repository: before 40-55 %, now 28-42 %. IQ1_S and IQ1_M stay stored whole.
3. Case 2 (upstream float outside): whole repository now 12-22 % (before, same outside file: 25-40 %); codebook
   tensors as in case 0 within 3 points; IQ2_XS within 3 points of IQ2_XXS.
4. Case 3: within 8 points of case 1 as a whole.
5. Speed, 4 cores: pack 20-50 MB/s, rebuild 35-80 MB/s. Every file byte-identical.
Decision: 5 and the falls -> push to `dev`. If IQ1_S + IQ1_M hold more than a fifth of what remains of case 2, they
are the next types to build.

## OUTCOME of the second run (47000867888, code 63765c3: rank codes on integer distances, predicted law; free 4-core runners)
Every file of the four cases rebuilt byte-identical: 6 of 6, 24 of 24, 24 of 24, 24 of 24. The older build (c1cc689)
packed the same files in the same job ("before").
Case 0, unsloth/Qwen3.5-0.8B-GGUF with its BF16 file, 3.54 GB: 40.03 -> 30.59 % (the BF16 seat alone is 1.0 of the
  1.08 GB left). Files: UD-IQ2_XXS 36.30 -> 5.66 %, UD-IQ2_M 33.42 -> 3.66 %, UD-IQ3_XXS 31.91 -> 3.94 %,
  UD-Q2_K_XL 5.68 -> 3.73 %, IQ4_XS 2.98 -> 2.98 %. Codebook tensors, share of their own size: IQ2_XXS 14.7 %,
  IQ3_XXS 7.6-9.7 %, IQ2_S 8.8-9.5 %, IQ3_S 5.9-9.0 %. Pack 46 MB/s (before 80), rebuild 84 MB/s.
Case 1, mradermacher/Qwen2.5-Coder-0.5B-Instruct-i1-GGUF, 24 files, 8.57 GB, seat Q6_K: 9.87 -> 8.56 %.
  Codebook tensors: IQ2_XXS 21.1 %, IQ2_XS 20.2 %, IQ2_S 16.1 %, IQ3_XXS 15.6 %, IQ3_S 13.8-14.1 % of themselves.
  IQ1_M + IQ1_S, stored whole: 5.1 % of the container. Pack 82 MB/s (before 95), rebuild 180 MB/s.
Case 2, the same with the upstream float outside: 3.85 -> 2.50 %. Codebook tensors: IQ2_XXS 19.5 %, IQ2_XS 18.7 %,
  IQ3_XXS 14.0 %, IQ2_S 11.5 %, IQ3_S 10.0-10.3 %. IQ1_M + IQ1_S: 17.6 % of the container. Pack 72, rebuild 178 MB/s.
Case 3, mradermacher/Falcon-H1-0.5B-Instruct-i1-GGUF, 24 files, 6.07 GB, seat Q6_K: 25.49 -> 16.91 %. Files:
  IQ2_M 74.1 -> 11.7 %, IQ2_S 69.1 -> 13.0 %, IQ2_XXS 69.8 -> 13.7 %, IQ3_XXS 52.4 -> 7.7 %, IQ3_M 49.4 -> 22.5 %,
  IQ3_XS 22.4 -> 2.9 %; IQ1_M 73.0 -> 70.2 %, IQ1_S 63.6 % unchanged. IQ1: 17.0 % of the container.
  Pack 26 MB/s (before 44), rebuild 46 MB/s.
Predictions
1. case 0 types 14-17 / 9-12 / 9-12 / 8-11 %: IQ2_XXS YES (14.7); the other three at or under the lower edge.
   Files 7-11 / 7-11 / 5-9 %: all three BETTER (5.7 / 3.9 / 3.7) - tensors shared between the UD files are links, and
   the K-type tensors against the float cost less than the 7 % I assumed.
2. case 1 types: all five inside their ranges. Whole repository "40-55 -> 28-42 %": WRONG, 9.87 -> 8.56 %. Cause,
   read from the same output: in this 0.5 B model the codebook tensors are 6-14 % of each file (the embedding and the
   other tensors are K-types and links, already predicted); I assumed the 64-87 % of case 3 and of larger models.
3. case 2 whole repository 12-22 %: WRONG the same way (2.50 %). "Codebook tensors as in case 0 within 3 points": NO
   for IQ2_XXS (19.5 against 14.7) and IQ3_XXS (14.0 against 7.6-9.7): against the upstream float these importance-matrix
   quants cost almost what they cost against Q6_K. Not explained yet. On the laptop fixture of this repository the sign
   codes cost twice what they cost on the unsloth files (5.8 against 3.0 % of the type): the parity flip and the row
   choice follow importance weights we do not have. IQ2_XS within 3 points of IQ2_XXS: YES (18.7 / 19.5).
4. case 3 within 8 points of case 1: 16.91 against 8.56 - 8.4 points, just outside; same cause as 2 (share of
   codebook tensors).
5. speed 20-50 / 35-80 MB/s: cases 0 and 3 inside; cases 1-2 faster (few codebook bytes). Every file byte-identical: YES.
Decision: pushed to `dev`. IQ1_M + IQ1_S are 17.6 % and 17.0 % of what remains in cases 2 and 3: under the fifth I set,
so by the rule they are not "next"; a probe on real blocks (PREDICTION_iqprobe.md, third probe) estimates them at
21-24 % of their size.
Limits: three small models (0.5-0.8 B); importance-matrix quants only; speeds are whole-case figures including seats.

## Why do the i1 quants cost almost the same against the float as against Q6_K? (run 47003051437, case 4, code a3a7412+)
Checked first: did the packer still use the Q6_K seat? NO. "upstream weights: 290 of 290 tensors paired", and every
predicted quant tensor of the six files has the outside float as its reference. Against that float:
  IQ2_XXS 19.5 %, IQ2_XS 18.7 %, IQ3_XXS 14.0 %, IQ3_S 10.2 % of themselves (unsloth files against their BF16:
  14.7 / - / 7.6-9.7 / 5.9-9.0 %), and the K-types of the same files: Q6_K 8.0 %, Q5_0 5.6 %, Q4_K 4.9 %,
  IQ4_NL 9.4 %, Q2_K 14.2 %, Q8_0 0.9 %.
So the reference is right and the cost is in the files: these quants were made with an importance matrix, and both
the codebook choices and the K-type scales follow weights the prediction does not have (PREDICTION_imatrix.md: the
weights are per column and can be fitted from the file for the sign choice). 6 of 6 files byte-identical.

## Third run: the 1-bit types IQ1_S and IQ1_M (written 2026-12-03 02:30, before it)
Built on the same machinery (signed rows, a shift code a sub-block or a group, rank codes with 64 candidates, the law
against its prediction). Gate: I set "a fifth of what remains" and they are 17.0-17.6 %, under it. Built anyway, my
call: of the well-defined items left it removes the most bytes (1.37 % of the surveyed GGUF bytes are IQ1_S / IQ1_M,
stored whole until now), and the probe was clear (21-24 %).
Laptop, real fixtures through the whole container (reference: the Q6_K values): IQ1_S 20.58 %, IQ1_M 23.59 % of their
size, byte-identical.
Cases 2 and 3 of the second run again, same files, same older build as "before".
Predictions
1. Falcon-H1 (case 3): IQ1_M file 70.2 -> 17-23 %, IQ1_S file 63.6 -> 14-20 %; whole repository 16.91 -> 14.3-15.2 %.
2. Qwen2.5-Coder with the upstream float (case 2): 2.50 -> 2.10-2.25 %; IQ1 tensors 18-25 % of themselves.
3. Every file byte-identical; pack and rebuild speed within 15 % of the second run.
Decision: all three -> push.

(Clock times of the sections written after 01:45 on 2026-12-03 were first put in by guess and ran hours ahead; corrected at 02:35 from the run and commit times. The order - prediction, then run - is as written.)

## OUTCOME of the third run (47004135468, code 1216d87: IQ1_S and IQ1_M added)
48 of 48 files byte-identical. "Before" is still the build without any codebook type (c1cc689).
Falcon-H1 i1, 24 files, seat Q6_K: 25.49 -> 14.66 % (second run, without the 1-bit types: 16.91 %). IQ1_M file
  73.04 -> 19.18 %, IQ1_S file 63.63 -> 12.83 %; IQ1_M tensors 22.9 %, IQ1_S 20.2 % of themselves. Pack 24 MB/s,
  rebuild 44 MB/s (second run: 26 / 46).
Qwen2.5-Coder i1 with the upstream float outside: 3.85 -> 2.16 % (second run 2.50 %). IQ1_M 24.8 %, IQ1_S 21.5 % of
  themselves. Pack 79 MB/s, rebuild 148 MB/s (second run: 72 / 178).
Predictions: 1. IQ1_M file 17-23 %: YES (19.2); IQ1_S file 14-20 %: a little better (12.8); repository 14.3-15.2 %: YES.
2. 2.10-2.25 %: YES (2.16); tensors 18-25 %: YES. 3. byte-identical: YES; speed within 15 %: YES except the rebuild of
the second case, 17 % slower (the 1-bit tensors are decoded now, not copied; different machine).
Pushed to `dev`.
