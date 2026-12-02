# Is there a reference elsewhere on the Hub for repositories with no float file? (written 2026-12-02 20:50, before any run)

Survey (300 most-downloaded GGUF repositories, 66.7 TB): 32 repositories hold neither a float file nor a Q8 (group D),
7.3 % of the bytes. They pack to ~95 % today (HauhauCS 96.8 %). One case was measured by hand: with the right file of
ANOTHER repository HauhauCS costs 7-21 %; with the file its model card points to, 72 %.

Sizing first: 75 % of group D's bytes are four repositories of 0.5-1.2 TB (files of 80-300 GB). They cannot be packed on
a free 87 GB machine. So this run is two things:
 (a) a remote score for every case, giants included: headers and 8 sampled tensors are fetched by range requests
     (tens of MB), score = share of the target's codes the candidate predicts exactly;
 (b) the real container + exact rebuild only where target <= 26 GB and reference <= 45 GB.
The size of a giant is then COMPUTED from its score through the measured (score, size) pairs - never called measured.

Discovery is automatic (Hub API): quantisations and fine-tunes of the card's base model and of the base's base, a name
search, and the rule "-i1-GGUF" -> "-GGUF". No hand-picked references.

16 cases: HauhauCS (known answer, tests the discovery) + 15 of group D, the four giants among them.

Predictions
1. Discovery finds a candidate with score >= 0.5 for: HauhauCS yes (75 %: the huihui file must come up through the name
   search); over the 15 others, 6-10 of 15. Gated repositories (Google's QAT) will not list without a token: 1-3 cases lost.
2. Sibling repositories of the same publisher (Sage Q4_K_M <- Sage Q8_0; an imatrix repository <- its static sibling):
   score 0.85-0.99 for static quants, 0.6-0.9 for imatrix quants.
3. The four giants: a reference with score >= 0.5 exists for at least 2 of 4 (they are quantisations of released open
   weights; someone publishes a Q8 or a float GGUF: 60 %).
4. Measured size against score, over the cases that get a full measurement (expected 3-6 cases): monotone - a higher
   score never gives a larger file (Kendall tau >= 0.8). From the HauhauCS pair runs: 7 % at the best reference,
   18-21 % at a quantised base, 72-74 % at the wrong base.
5. Speed: scoring one candidate takes under 60 s and under 150 MB of traffic.

Decision
- 1-3 hold: the weak spot "no float file" is closed in principle for most of group D; the number for the giants is a
  computed one and the next step is one giant measured for real on a machine with enough disk (Colab, with her OK on units).
- discovery fails (score < 0.5 for most): the references exist only outside GGUF (safetensors of the base). Then the
  next step is a reference read straight from safetensors - the float values are the same, only the container differs.

## OUTCOME of the first pass (2026-12-02 22:40; run 46942864467, 14 of 16 jobs finished when this was written)
Best reference found automatically, score = share of sampled codes predicted exactly:
HauhauCS 0.14 (FAILED: a reference with score 1.00 exists, the search did not reach it) | HyperCLOVAX 1.00 |
Sage Q4_K_M 1.00 (the publisher's own F16 repository) | Sharp-Spark 1.00 | mradermacher i1 1.00 (its static sibling) |
Swift 0.99 | Underdog-Saluki 0.91 | Google QAT Q4_0 1.00 | deepseek-v4.1-flash (1.23 TB) 0.95 |
GLM-5.3-Flash-CYBER (1.0 TB) 0.45 | Hy4-preview (0.93 TB) nothing found | Hy4-Flash-Maya (0.5 TB) 0.95 |
mudler Ornith APEX 1.00 | POCKET-Darwin 0.48.
Measured for real (reference named, rebuild exact in all three): Sharp-Spark 98.76 -> 12.15 %; mradermacher i1-Q6_K
99.86 -> 6.88 %; Google QAT Q4_0 94.79 -> 0.06 % (the same tensor bytes sit in another repository).
Predictions: 1 - HauhauCS FAILED; of the others 10 of 13 reached 0.5 (predicted 6-10 of 15): held.
2 - sibling repositories: 1.00 for both, the imatrix one too (predicted 0.6-0.9 for it): better.
3 - giants: 2 of 4 with a reference above 0.5: held. 5 - 25-140 s and about 20 MB a candidate: held.
Failures and their causes
- HauhauCS: its card names the plain base; the right references are quantisations of OTHER variants of that base
  (the QAT checkpoint, a sibling fine-tune). The search looked one step down the model tree, they are two steps down;
  and "Gemma4" in its name does not match "gemma-4" in a name search.
- HyperCLOVAX: the reference has the same file name as the target; pack refuses two files of one name. A job defect.
- Sage, mudler, Swift, Underdog: not measured because of a fixed 45 GB cap on the reference although the disk had room
  for two of them.
- Hy4-preview, GLM-CYBER, POCKET-Darwin: no GGUF relative close enough. Their ORIGINAL weights (safetensors) were not
  among the candidates at all.

## Second pass (written 2026-12-02 22:45, before the run; mode xscore2, 18 jobs)
Two steps through the model tree; candidates ranked by name similarity; the base's safetensors scored remotely
(pairing by element count + sample); same-name references renamed; the full measurement whenever the disk allows,
with both laws='predict' and laws='fast'.
Predictions
a. HauhauCS: a reference with score >= 0.9 is found: 70 %.
b. Upstream safetensors reachable (not gated) and paired with score >= 0.9 for at least 2 of
   {GLM-CYBER, POCKET-Darwin, Hy4-preview}: 45 %. Gated upstreams (Google, Naver) are lost.
c. New full measurements (expected 4-7 cases): 6-15 % of the target wherever the score is >= 0.95; laws='fast' within
   1.5 points of laws='predict' and rebuilding 2-8x faster.
d. Group D computed from the scores: from ~95 % today to 25-45 % (first pass alone gives about 38 %).

First pass, the last two jobs (2026-12-02 23:15): DeepBeepMeep/MiniMax-H3 Q4_K_M 14.6 GB, reference found by name
search (a Q8_0 in another repository, score 0.991): 97.10 -> 7.48 % of the target, rebuilt exact; rebuild only 6 MB/s
(old code, and a 27.5 GB reference on a 16 GB machine). cyjin-yl Qwen3.8-27B IQ4_XS 16.5 GB, reference a Q8_0 of the
same fine-tune in another repository (score 0.9996): 98.77 -> 4.97 %, rebuilt exact, 32 MB/s.
First pass in all: 16 repositories, a reference with score >= 0.9 for 12; five measured for real
(12.15 [9.30 with the new code], 6.88, 0.06, 7.48, 4.97 % of the target); all five rebuilt exact.

## OUTCOME of the second pass (2026-12-03 00:10; run 46956426387, 18 jobs; `xscore2_results/`)
Twelve repositories measured for real, each with laws='predict' and laws='fast'; all 24 rebuilds EXACT.
% of the target file: alone | reference named, predict | fast | rebuild MB/s predict / fast | the reference found
HauhauCS Q4_K_M 7.4 GB        96.82 | 0.05 | 0.05 | 105 / 116 | the SAME file re-uploaded in another repository
HyperCLOVAX Q4_K_M 1.1 GB     97.37 | 0.10 | 0.10 | 509 / 513 | the same quant in another repository
Sage-A1.5 Q4_K_M 21.7 GB      97.16 | 0.14 | 0.87 |  15 /  66 | the same quant re-uploaded
Google QAT Q4_0 7.0 GB        94.79 | 0.06 | 0.06 | 242 / 226 | a re-upload
cyjin Qwen3.8-27B IQ4_XS 16.5 98.77 | 4.47 | 4.49 |  38 /  46 | a Q8_0 of the same fine-tune elsewhere
DeepBeepMeep MiniMax-H3 14.6  97.10 | 4.53 | 6.67 |  12 /  42 | a Q8_0 elsewhere
leejet MiniMax-H3 Q4_K_M 18.8 96.62 | 6.79 | 7.91 |  23 /  57 | a Q8_0 elsewhere
mradermacher i1-Q6_K 7.4      99.86 | 6.90 | 7.78 |  44 /  53 | the static sibling's f16
Sharp-Spark Q6_K_XL 3.6       98.76 | 9.30 | 9.30 | 257 / 226 | a Q8_0 elsewhere
Swift IQ3_S 12.1              99.22 | 42.94 | 43.47 | 22 /  32 | bartowski bf16, score 0.989
Underdog IQ2-mix 8.3          99.31 | 79.04 | 79.05 | 33 /  44 | unsloth Qwen3.8-27B Q8_0, score 0.914
Not packed (too large for the machine): mudler Ornith 35B (score 1.00), RVN IQ3_S 88.9 GB (0.989), Hy4-Flash-Maya
(0.952), deepseek (0.947), POCKET-Darwin (0.485), GLM-CYBER (0.446), Hy4-preview (nothing found).

Predictions
a. HauhauCS, a reference >= 0.9 found: held - but what it found is an identical re-upload of the file itself.
b. Upstream safetensors paired >= 0.9 for at least 2 of {GLM-CYBER, POCKET-Darwin, Hy4-preview}: FAILED, 0 of 3 -
   their cards name no repository with safetensors (GLM's base is itself a quantised repository; Hy4-preview names
   none). Where upstream safetensors exist the remote pairing worked for small models (Spark 0.99, Cyber-Ornith 1.00,
   Google QAT 1.00) and only partly for larger ones (2-4 of 8 tensors: Sage, Qwen3.8-27B, Ornith 35B).
   Cause not measured; suspected: tensors the converter concatenates (attn_qkv) have no upstream tensor of the same
   element count, and the row-order search is switched off in the remote scorer.
c. "6-15 % wherever the score is >= 0.95": FAILED for Swift (0.989 -> 42.9 %); Underdog 0.914 -> 79 %.
   Cause: the score is taken on the 8 largest tensors of types the coder predicts; a file whose bytes are mostly in
   other types (IQ3_S, IQ2 mixes) scores high on a small part of itself. The scorer must also report which share of
   the file is in predictable types (job `cover`, running). 'fast' within 1.5 points of 'predict': held in 10 of 11
   (MiniMax +2.1); rebuild 1.1-4.4x faster where the law is predicted.
d. Group D computed from the scores: WITHDRAWN until the coverage is known - the scores of the 0.5-1.2 TB
   repositories (deepseek: an IQ2_XXS / Q2_K file; Maya: IQ4_XS) may be of the same kind as Swift's.
Honest reading of the four 0.05-0.14 % cases: they are byte-identical re-uploads. Xet's cross-repository
deduplication on the Hub removes those too; our per-repository Xet figures do not include it. What is ours is the
4.5-9.3 % group: a quant rebuilt from a DIFFERENT file (a Q8_0 or float file of the same weights).

## Type coverage of the target files (2026-12-03 00:20; job `cover`, run 46982111292; `cover_results/result.txt`)
Share of a file's tensor bytes in types the coder predicts at all:
Swift IQ3_S 73.5 % (the rest IQ3_XXS 17 %, IQ2_S 7 %) -> explains most of its 42.9 %;
Underdog IQ2-mix 33.7 % (IQ2_XXS 28 %, IQ2_S, IQ2_XS, IQ1_M) -> explains its 79.0 %;
deepseek-v4.1-flash IQ2_XXS-Q2_K (365.7 GB) 19.0 % (55 % is an int8 type of a fork, 25.5 % IQ2_XXS): its score of 0.947
says nothing about four fifths of the file; Hy4-preview: the Q4_K_M file 100 %, the IQ1_M and STQ1_0 files 12 %;
Hy4-Flash-Maya: the IQ4_XS shard 100 %, its second shard an unknown type id 43, the IQ3_XXS files 31 %;
GLM-CYBER, mudler, POCKET-Darwin, RVN, MiniMax, cyjin, Sage, Cyber-Ornith, Sharp-Spark, HauhauCS: 100 %.
So for the four repositories that hold 75 % of group D's bytes: one is mostly in types the coder does not predict
(deepseek), one has no reference (Hy4-preview), one is a fine-tune with no close relative (GLM-CYBER, score 0.45),
one is mixed (Maya). Group D as a whole is NOT solved by outside references; the repositories of group D under
100 GB that are in predictable types are (4.5-9.3 % measured). The share of the Hub's bytes by type is being
measured (PREDICTION_typeshare.md).
