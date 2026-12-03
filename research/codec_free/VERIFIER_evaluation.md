# Evaluation: a verifier "this GGUF quant is an exact derivation of those float weights" (2026-12-03)

Sofi's question: the paper arXiv 2610.19498 describes a gap - a signature covers the float weights W, people run a
quantised file Q, and nobody can check that Q is what the quantiser makes of W without the uploader's build.
"I think we can do this." This note evaluates it: what is already built, one cheap measurement, what is missing,
what would have to be measured before any claim. Prior art first: PRIOR_ART_gguf_recipe.md (the idea of re-deriving
quants is published; so is the cause "fused multiply-add differs by build").

## 1. What the claim would be
For a GGUF file Q, an upstream safetensors repository W and (for matrix-made files) the shipped importance matrix M:
every quantised tensor of Q is byte for byte what ggml's quantiser writes for its tensor of W (and M), for ONE
arithmetic class of the build, found by search - no build flags, compiler or binary disclosed by the uploader.
The paper needs two things disclosed (the floating-point-contraction setting and the per-tensor type recipe) and then
re-derives 7 of 8 files in 4 repositories by running llama-quantize; an older release did not re-derive.
Here the type of each tensor is read from the file's own header and the build class is searched (3 classes so far,
each with or without the fp16 reading of the float).

## 2. The packer already computes the verdict
`_code_cbx` and `_code_quant` re-compute each tensor and store what differs. The stored difference IS the verdict:
no difference = exact derivation; a patch list = the blocks nobody can explain. A report mode needs no new
mathematics, only bookkeeping (not built):
- per tensor: exact / k blocks not reproduced (their indices) / float tensor equal to upstream after the dtype
  conversion / not paired with an upstream tensor;
- per file: "exact derivation under class C" only if EVERY quantised tensor is exact under the SAME class. The packer
  lets each tensor choose its class (about 2.6 bits of freedom a tensor); one class a file leaves 2.6 bits a file;
- a row order (`pm`, met on SmolLM2) must be explained by the tokenizer or reported: a permuted embedding table is a
  different model if the tokens are not permuted with it.

## 3. Measured: what the verdict says on honest files (verifier_fixture.py, real blocks in C:/tmp/iqdata)
Share of blocks that are an exact derivation: the law AND the codes re-computed from the float weights, nothing taken
from the file but the type; one class a fixture. Prediction and outcome are in PREDICTION_imxlaw.md.
| uploader, build | types at 100 % | not at 100 % |
|---|---|---|
| mradermacher i1, 2024 (matrix) | IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, Q3_K, Q6_K, Q4_0, Q4_1, Q5_0 (32,756-262,080 blocks each) | Q4_K: 2 of 32,756 blocks; Q5_K: 3 of 32,768; Q5_1: 1 of 262,080 |
| bartowski, 2024 (matrix) | Q3_K, Q4_K, Q5_K (32,768 each) | Q6_K fixture not checkable (its tensors are not in the matrix file at hand) |
| bartowski, 2026 (matrix, no fusion) | IQ2_S, IQ3_XXS, IQ3_S, Q4_K (32,768 each) | - |
| mradermacher static, 2024 | IQ4_NL, IQ4_XS, Q4_K, Q5_K, Q6_K, Q5_0, Q5_1, Q8_0 | Q3_K: 95.96 % (1,323 of 32,756 blocks; its plain search has no fused form in the port) |
| unsloth | - | IQ4_NL 99.912 %, IQ4_XS 99.869 % (cause not found, see STATUS.md) |
Tamper test: one bit flipped in 5 exact blocks of each fixture (a code or scale bit) - the blocks that lose the
verdict are exactly those 5, on every fixture tried (24 fixtures; verifier_fixture_result.txt). That is true by construction (the comparison is
byte for byte); the test checks the plumbing, it is not evidence of anything deeper.
Cost of a verdict = one quantisation pass: K types 35-79 MB/s on 4 server cores, codebook types 0.6-2.7 MB/s a
thread (the same speed as ggml's own routine, PREDICTION_imxlaw.md).

What this means: for most types of two uploaders a pass / fail verdict exists today. Where honest files leave
unexplained blocks, a verifier cannot tell them from tampering - and Q4_K (the main type of Q4_K_M, the most
downloaded file) is at 2 blocks in 32,756 on one of the two uploaders. Until those are explained the honest statement
there is "all but k blocks derive exactly; here are the k blocks", which is a triage tool, not a proof.

## 4. Gaps, in the order they matter
1. Unexplained blocks on honest files: Q4_K / Q5_K 2-3 per 32,000 (mradermacher 2024), static Q3_K 4 %, unsloth
   0.1-2 %, Q5_1 one block. Each needs its cause found the way the codebook types were (trace a missed block).
2. Metadata is not checked at all: the header (tokenizer tables, chat template) is stored raw by the packer and not
   derived from upstream files. A changed chat template is a known attack surface and is outside the tensor check.
3. Coverage is unknown: files quantised before the 2024 quantiser (older search code), other compilers (clang differs
   from the gcc mask in 2 of 4096 IQ1_S blocks; another C library's qsort changes IQ1 blocks with equal weights -
   measured against the reference build today), architectures whose tensors the pairing does not map, gated
   upstreams (not reachable without her token: not used without her word), models above 1.7 B (never run whole).
4. A sample is not a verdict: checking 2,000 random blocks finds careless damage, never a targeted edit of one row.
   The paper says the same of statistical tests. A real verdict reads the whole file.
5. The matrix must be shipped: a recomputed one does not match (the paper) - same here, the container needs the file.

## 5. The number that would decide it: the paper's Independent Verifiability Rate WITHOUT a recorded environment
Design (not run; needs her go-ahead because it touches about 200 repositories from the free runner):
- sample: the most-downloaded GGUF repositories (the paper took 200), one Q4_K_M file each (the paper's target) plus
  one codebook file where the repository has one;
- upstream from the card's `base_model`; matrix = the repository's own matrix file if there is one; no token: a gated
  upstream is counted as "not reachable", not worked around;
- per file 8 tensors x 256 row-aligned random blocks by range requests (`xscore_job.Remote`, `xscore2_job.RemoteST`
  exist): about 10-20 MB a repository, 2-4 GB and under an hour on one free runner for 200 repositories;
- outcome classes per file: exact on the sample under one class / >= 99.9 % of blocks / partly / not derived /
  upstream not reachable / tensors not paired.
Prediction (written 2026-12-03 before any run): exact on the sample 30-50 % of the files whose upstream is reachable;
exact or >= 99.9 %: 45-65 %; upstream not reachable or gated: 15-30 % of the repositories. Limits I expect: 2023
files of the old quantiser, gated upstreams, unsloth's unexplained blocks.
What it decides: above about 50 % exact on a popularity sample, "environment-free re-derivation of the files people
actually download" is a result the paper does not have (its 0 of 198 is under recorded inputs; 7 of 8 after
disclosure) and the work on gaps 1-2 is justified. Below about 20 % the method covers two uploaders and little else.
The census measures how many files are verifiable in principle; it does not verify them (gap 4).

## 6. Who would pay - what is and is not known
Candidates: a hub (a "derivation checked" mark next to its malware scanners), model-signing efforts (the paper's
setting: the signature covers W, not Q), vendors that scan model files, companies with an internal model registry.
Known: the paper (2026-10) and ggufpacker's reproducibility PR to llama.cpp (open since 2026-07) show the problem is
recognised. NOT known: that anyone pays for it; how often quantised weights (rather than templates or loaders) are
the attack path in practice; whether llama.cpp merges the deterministic flag - if it does, NEW files can be checked
by anyone with the binary once uploaders record the build, and this method keeps only the existing files and the
uploaders who record nothing. No market figure is given here because none was found.

## 7. Verdict
Technically yes, and most of it exists: the derivations, the class search and the patch list are in the package and
give a clean verdict for 14 quant types of mradermacher's 2024 build and for the bartowski files checked. It is not
yet a verifier one could publish as such: (a) honest Q4_K / Q5_K files still show 2-3 unexplained blocks per 32,000,
(b) metadata is unchecked, (c) coverage beyond three uploaders and small models is unmeasured.
Cheapest next step with the most information: the census of section 5 (one runner job, existing range-request
code), because its number decides whether (a)-(c) are worth doing.
