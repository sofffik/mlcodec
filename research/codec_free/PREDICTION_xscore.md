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
