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
