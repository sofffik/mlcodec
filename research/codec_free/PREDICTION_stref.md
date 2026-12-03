# The float GGUF file as a function of the upstream safetensors (written 2026-12-02 21:00, before the probe)

Idea (mine, a consequence of the external references built today): a quant repository's float file (F16 / BF16 / F32
GGUF) is a conversion of the model's original safetensors weights, which are almost always on the Hub already, in the
model's own repository. Today the float file is the "seat": stored through the float coder at ~80 % of its size, and
everything else is predicted from it. If the float file is itself predicted from the upstream safetensors, it costs
almost nothing, and repositories with no float file at all (groups C and D of the survey) get a float reference too.

Sizing before measuring (computed from the survey and run 7, not measured):
- group B (has a float file, 79.5 % of GGUF bytes): the float file is roughly 10-15 % of a repository and costs ~80 %
  of itself: 8-12 points of our 43.4 %.
- group C (Q8 only, 4.2 %): the Q8 seat costs ~85-90 % of itself.
- group D (neither, 7.3 %): ~95 % today.
If the conversion is predicted exactly, the 11-repository figure 43.4 % would fall to roughly 30-33 % (computed).
Xet stores 81.3 %.

Probe (cheap, no container change): one small model whose upstream safetensors and whose float GGUF are both public.
Range requests only: both headers, and for a spread of tensors a slice of up to 4 MB of the same weights from both.
Pairing of tensors WITHOUT a name table: same number of elements, and among those the one whose cast equals the GGUF
slice in the most positions.

Predictions
1. Every GGUF float tensor finds a safetensors tensor of the same element count: >= 95 % of the float bytes.
2. After the cast the converter applies (f32 or bf16 -> f16 by round-to-nearest; f32 kept for 1-D tensors) the sampled
   values are bit-identical in >= 99.9 % of positions for the 2-D weights. Where a converter rewrites a tensor
   (some embeddings, some norms) the tensor falls back to today's coding.
3. So the float file's cost goes from ~80 % to under 2 % of its size (the residual positions + the pairing table).
4. Risk that the prediction fails outright (tensors permuted, renormalised or merged by the converter for this
   architecture): 25 %.

Decision
- 2 holds on the probe: build safetensors as a kind of external file (a reader of its header; pairing by element count
  and sample; the existing "float against a reference" segment does the rest), then measure whole repositories on the
  free runners, and re-rank the survey groups.
- 2 fails: record which tensors and why; the float seat stays as it is.

## Probe outcome (2026-12-02 21:25, laptop, range requests, 40 MB of traffic a model; `stref_probe.py`, `stref_diag.py`)
- bartowski/Qwen2.5-0.5B-Instruct-GGUF f16 against Qwen/Qwen2.5-0.5B-Instruct: 24 tensors sampled, 100.0000 % of the
  values bit-equal after the cast; float file cost 0.00 % against 84.7 % today.
- bartowski/SmolLM2-360M-Instruct-GGUF f16: everything bit-equal except attn_q of every layer (3.2 % equal): the
  converter permutes the rows of q and k for llama-architecture models. Cost 3.8 % on the sample.
- Qwen's OWN GGUF (Qwen/Qwen2.5-0.5B-Instruct-GGUF fp16): embeddings and biases bit-equal, every layer matrix NOT -
  correlation 0.90-0.99 with the published weights but 33-74 % apart in size. It is another checkpoint, not a
  conversion artefact. Prediction 2 FAILED on this file for that reason; such tensors keep today's coding.
Predictions 1 and 3 held on the two third-party files. Built: safetensors as a kind of external file (commit acd0628).

## Whole repositories (written 2026-12-02 21:50, before the run; mode stref, 13 jobs)
The eleven benchmark repositories (ours 43.40 % of raw in total, real Xet 81.28 %) and the two probe repositories,
each packed without and with the upstream weights; upstream found automatically from the card.
Predictions
- upstream found and downloadable: 8-10 of 13 (Google's are gated; two cards name no base).
- where the float file IS a conversion of the upstream weights (third-party converters: unsloth, bartowski, ccore,
  turintech, handy-computer): the float file falls from ~80 % to under 5 % of its size, the repository by 8-20 points.
- official conversions (Qwen's own GGUF): no change or a small one (embeddings only).
- fine-tunes whose card names the ORIGINAL base (HauhauCS, Ternary-Bonsai, Sharp-Spark): no change - the weights differ.
- the eleven together: 43.4 % -> 34-39 %.
- every rebuild exact (95 %); pack speed with upstream within 0.7-1.2x of without.
Decision: a fall of 4 points or more on the eleven -> this becomes the default advice ("name the upstream weights"),
the row permutation of q/k is added next, and the survey groups are re-ranked. Under 2 points -> kept as an option,
no further work.

## OUTCOME, whole repositories (2026-12-02 22:35; run 46954918533, 13 jobs; `stref_results/`, table in SUMMARY.txt)
Every measured repository (12 of 13) rebuilt EXACT: all files, sha256, from container + upstream weights.
% of raw: real Xet | ours before tonight | ours now without upstream | with the upstream weights named
Qwen3-ASR-1.7B 90.43 | 18.90 | 18.80 | 0.64      bge-large 81.43 | 22.14 | 22.04 | 0.13      MiniCPM5-2B 99.91 | 46.30 | 46.10 | 0.29
unsloth Qwen3.5-0.8B 47.94 | 12.37 | 12.14 | 4.11  Sharp-Spark 82.74 | 45.95 | 43.18 | 4.73    Qwen2.5-1.5B (official) 80.70 | 22.80 | 22.71 | 15.99
gemma-E2B Artemis 67.76 | 47.83 | 47.39 | 21.79    ccore 3D-Coder 98.66 | 64.17 | 62.99 | 56.49  Ternary-Bonsai 79.16 | 66.24 | 66.22 | 61.50
HauhauCS 98.69 | 95.29 | 95.29 | 78.83             OmniVoice 88.88 | 38.87 | 38.80 | not measured
bartowski Qwen2.5-0.5B - | - | 9.82 | 1.32         bartowski SmolLM2-360M - | - | 10.76 | 1.30 (290 of 290 tensors paired: the row order was found)
THE ELEVEN (109.0 GB): Xet 81.27 % | before tonight 41.55 % | now 41.10 % | with upstream weights 24.32 %.

Predictions
- upstream found and downloadable for 8-10 of 13: 12 (Google's QAT repository listed and downloaded without a token).
- third-party conversions fall by 8-20 points: 8.0 (unsloth), 8.5 and 9.5 (bartowski), 18.2 (handy-computer),
  21.9 (bge), 25.6 (turintech), 45.8 (MiniCPM5): held or better.
- official conversion (Qwen2.5-1.5B): "no change or a small one": -6.7 points; 115 of 339 tensors paired. Partly held.
- fine-tunes whose card names the original base, "no change": WRONG in the good direction for Sharp-Spark (-38.5: it
  holds the same weights as the base) and partly for HauhauCS (-16.5), ccore (-6.5), Ternary (-4.7): some tensors
  of a fine-tune are untouched copies of the base.
- the eleven together 34-39 %: 24.32 %. Better than predicted.
- every rebuild exact: held, 12 of 12.
- pack speed with upstream within 0.7-1.2x of without: FAILED in 4 of 12 (0.16x HauhauCS, 0.43x Ternary, 0.5x Artemis,
  0.69x Sharp-Spark). Cause: where the upstream does not match, a tensor is still coded against it and against the
  float coder, and the smaller is kept: the work is done twice. Where it matches, the speed is the same.
Defect of the job: OmniVoice's upstream has two files both named model.safetensors (in two folders); the job skipped it.
What is left in the 24.3 %: Ternary 7.9 GB, HauhauCS 6.2 GB (0.5 GB with the right reference - PREDICTION_xext.md),
ccore 4.4, OmniVoice 2.5, Artemis 2.3, Qwen2.5-1.5B 2.1 of 26.5 GB.
Decision, as written before the run (a fall of 4 points or more): "name the upstream weights" becomes the advice for
every GGUF repository; the row order is already built; the survey groups are to be re-ranked.

## Re-run on the final code (2026-12-02 23:10; run 46968021897; container version 7, checksummed file table)
bartowski Qwen2.5-0.5B 9.82 -> 1.32 % and SmolLM2 10.76 -> 1.30 %: the same sizes as before, rebuilt EXACT, 214 and
189 MB/s. OmniVoice, skipped in the first run because its upstream has two files of one name (the job now renames
one): 38.80 -> 0.38 % of raw, 797 of 798 tensors paired, all 8 files EXACT, rebuild 164 MB/s.
THE ELEVEN with OmniVoice measured: 22.06 % of raw (24.05 of 109.0 GB). Xet 81.27 %; ours before tonight 41.55 %.

## The 13 benchmark repositories again with tonight's code (written 2026-12-03 03:43, before the run; code fee76d3)
New since the last measurement (22.06 % with upstream weights named, 41.10 % without): the codebook types, the IQ4 law,
the plain search with a build mask, law differences modulo 2^16, the quantiser's own code rounding. No importance
matrix is passed in this job.
Predictions
1. with upstream named, 109 GB: 21.2-21.8 % (22.06 before). The total is held by repositories this work does not
   reach (Ternary 61.5 %, HauhauCS 78.8 %, ccore 56.5 %: no matching float); the gain is inside the small ones.
2. Qwen3-ASR 0.64 -> 0.15-0.4 %; bge-large 0.13 -> 0.03-0.09 %; MiniCPM5 0.29 -> 0.05-0.2 % (static quants: exact codes,
   exact laws); unsloth Qwen3.5-0.8B 4.11 -> 2.3-3.3 % (its UD-IQ files); bartowski Qwen2.5-0.5B 1.32 -> 0.9-1.2 % and
   SmolLM2 1.30 -> 0.9-1.2 % (importance-matrix quants without their matrix: only the codebook files and Q8_0 move).
3. without upstream: 40.2-40.9 % (41.10).
4. every repository rebuilt exact, as before.

### Outcome (run 47013873546, read 2026-12-03 04:15; 13 jobs, every repository rebuilt EXACT; tables in stref_results3/)
| | predicted | measured |
|---|---|---|
| 1. with upstream named, 109 GB | 21.2-21.8 % | **19.53 %** (22.06 before): better than the range, prediction FAILED |
| 3. without upstream | 40.2-40.9 % | **39.06 %** (41.10 before): better than the range, FAILED |
| 2. Qwen3-ASR | 0.15-0.4 % | 0.03 % |
| 2. bge-large | 0.03-0.09 % | 0.02 % |
| 2. MiniCPM5 | 0.05-0.2 % | 0.03 % |
| 2. unsloth Qwen3.5-0.8B | 2.3-3.3 % | 1.28 % |
| 2. bartowski Qwen2.5-0.5B / SmolLM2 (no matrix passed) | 0.9-1.2 % | 0.70 % / 0.87 % |
| 4. rebuilt exact | all | all 13 |
Speed in this run (4 server cores): pack 27-84 MB/s with upstream, rebuild 28-243 MB/s (table).
Cause of the miss, read from the per-file tables: I wrote the ranges without listing each repository's quant types
(the lesson of the night before, not applied). turintech/gemma-4-E2B-it-Artemis fell from 21.79 % to 3.78 % and
alone is 1.9 of the 2.8 GB gained: it holds an IQ2_M file (IQ2_S tensors, a codebook type that had no coder:
75.97 % of its size without upstream, 7.72 % with) and a Q3_K_L file (45.73 -> 2.02 %). The same file moves the
"without upstream" figure (47.39 -> 33.00 %). Sharp-Spark 4.73 -> 1.89 %, unsloth 4.11 -> 1.28 %.
What still holds the total: Ternary-Bonsai 61.47 %, HauhauCS 78.83 %, ccore 55.72 %, Qwen2.5-1.5B 15.87 % (no float
that matches their quants); these four are 20.5 of the 21.3 GB left.
