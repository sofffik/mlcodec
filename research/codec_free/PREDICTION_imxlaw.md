# The K-type law of importance-matrix quants: predict it the way the quantiser made it (written 2026-12-03 02:38, before the probe)

Found tonight (run 47003051437): against the true upstream float, the K-type tensors of mradermacher i1 files still
cost Q6_K 8.0 %, Q5_0 5.6 %, Q4_K 4.9 % of themselves. Read in ggml-quants.c (master, fetched today): with an importance
matrix the quantiser does NOT run the search our prediction copies. It runs another one:
  Q4_K / Q5_K   weights qw[column] * sqrt(sigma2 + x^2), sigma2 = 2 * sum(x^2) / 256 over the block; make_qkx3 with
                (-0.9, 0.05, 36 steps) instead of make_qkx2 with (-1.0 / -0.5, 0.1, 20 / 15 steps); the block scale and
                the 6-bit integers from make_qp_quants (a weighted fit) instead of max / 63.
  Q6_K          make_qx_quants with weights qw[column] alone, instead of x^2.
The repository ships its matrix (imatrix.dat, 0.99 MB, 168 tensors; the weights of one tensor span 5 orders of
magnitude). Repositories holding 48.3 % of the surveyed GGUF bytes ship theirs.
Probe: laptop, real fixtures - four feed-forward tensors a type of mradermacher/Qwen2.5-Coder-0.5B-Instruct-i1-GGUF
(8192 blocks each) against the upstream float (Qwen/Qwen2.5-Coder-0.5B-Instruct), the matrix from the repository.
Three predictions of the law compared: today's (the no-matrix search); the matrix path with all weights equal; the
matrix path with the repository's weights.
Predictions (share of the scale / min integers predicted exactly, given the block's own d)
1. Q4_K: today's 35-60 %; matrix path, equal weights: 5-15 points more; with the repository's weights: 95 %+.
2. Q6_K: today's 30-60 %; equal weights: 10-25 points more (x^2 against flat is a large change); repository's weights 95 %+.
3. The law then costs under a fifth of what it costs today; the tensors fall from 4.9 % / 8.0 % towards the cost of
   their codes alone (about 1 %).
Decision: 1-2 hold with the repository's weights -> build it into the repo mode (the matrix file as one more outside
reference; without it, the equal-weights path when it predicts better). If the repository's weights do NOT give 90 %+,
the release of the quantiser differs from master in this code and I look at which constant.

## OUTCOME of the probe (2026-12-03 02:42, laptop; four feed-forward tensors a type, 8192 blocks each, mradermacher/Qwen2.5-Coder-0.5B-Instruct-i1-GGUF against the upstream float; `imxlaw_probe.py`; C: `gq_lawpred_w`)
                                     whole law of a block exact | d exact | scale integers exact | law, % of the tensor
Q4_K  today                                   0.0 %            0.1 %        51.8 %            4.70
      matrix path, equal weights              0.0 %            0.1 %        52.5 %            4.67
      matrix path, the repository's matrix   95.1 %           95.4 %        99.7 %            0.14
Q5_K  today                                   0.0 %            0.2 %        63.4 %            2.94
      matrix path, equal weights              0.0 %            0.3 %        69.5 %            2.72
      matrix path, the repository's matrix   94.8 %           95.1 %        99.8 %            0.11
Q6_K  today                                   0.0 %           25.4 %        50.4 %           16.19
      matrix path, equal weights              0.0 %           37.2 %        60.5 %           16.19
      matrix path, the repository's matrix   99.7 %          100.0 %       100.0 %            0.01
(the law cost here is the residual coded as the repo mode codes it; the packer keeps the raw law when that is smaller,
so "today" in a real container is at most ~8.6 % for Q6_K)
Predictions
1. Q4_K today 35-60 %: YES (51.8). Equal weights 5-15 points more: NO (+0.7) - the path without the weights is worth
   nothing. The repository's weights 95 %+: YES (99.7 %).
2. Q6_K today 30-60 %: YES (50.4). Equal weights +10-25 points: YES (+10.1), but the cost does not move. The
   repository's weights: YES (100.0 %).
3. law under a fifth of today's: YES - 1/34 (Q4_K), 1/27 (Q5_K), 1/1600 (Q6_K).
What it means: with the matrix file named, the law of an importance-matrix K-quant is nearly free; what is left of
such a tensor is its codes. The matrix is a 1 MB file that sits in the repository itself here.
Limits: one repository, one model (0.5 B), feed-forward tensors, one quantiser release; master's constants
(36 steps) matched this file - an older release may not. Q2_K, Q3_K, the 4_0 / 5_0 families, IQ4 and the codebook
types have matrix paths too: not ported. 5 % of the Q4_K / Q5_K blocks still miss d: not examined.
Decision: build it into the repo mode - the matrix file as one more outside reference.

## Whole repositories with their own matrix (written 2026-12-03 02:50, before the run)
Built: the matrix kept in the container, law coding 4 for Q4_K / Q5_K / Q6_K (commit 6f62467). Real fixtures through the
whole container, byte-identical: Q4_K 4.74 -> 0.18 %, Q5_K 2.97 -> 0.14 %, Q6_K 7.99 -> 0.04 % of the tensor.
Run: three mradermacher i1 repositories, every GGUF file, the upstream float outside, packed by this build without
and with the repository's imatrix.dat; "before" = the build of yesterday evening (c1cc689).
  case 5  Qwen2.5-Coder-0.5B-Instruct-i1 (8.6 GB): hidden size 896 is not a multiple of 256, so most tensors are NOT
          K-types here (Q8_0, Q5_0, IQ4_NL); K-types are about 160 MB of it.
  case 6  Qwen2.5-Coder-1.5B-Instruct-i1 (19.3 GB), hidden size 1536: K-types should dominate.
  case 7  SmolLM2-1.7B-Instruct-i1 (20.1 GB), hidden size 2048.
Predictions
1. case 5: 2.16 % without the matrix -> 2.03-2.10 % with it (a small share of K-type bytes).
2. cases 6-7: without the matrix 2.5-5 %; with it 35-60 % less. The Q6_K, Q5_K_M, Q5_K_S, Q4_K_M, Q4_K_S files fall
   under 0.8 % of themselves each; the Q3_K / Q2_K / Q4_0 / IQ4 files do not move (their matrix searches are not ported).
3. K-type tensors whose law takes the matrix search: 0.05-0.4 % of themselves.
4. speed: pack and rebuild 15-45 % slower with the matrix. Every file byte-identical.
Decision: 2, 3 and byte-identity -> push; then port the remaining matrix searches in the order of the bytes left.

## Why 5 % of the Q4_K / Q5_K blocks still missed d - found (2026-12-03 03:08, laptop, the same fixtures)
Hypothesis: the uploader's build of ggml fuses multiply-adds (the default of GCC at -O3 on x86), ours forbids it.
Test 1: the same C compiled with -ffp-contract=fast -mfma: whole law of a block exact 95.10 -> 99.77 % (Q4_K),
94.81 -> 99.77 % (Q5_K); Q3_K and Q6_K slightly WORSE (99.16 -> 98.59, 99.74 -> 99.10): the compiler here does not
fuse the same products as theirs. A compiler's own choice cannot be shipped anyway: two builds of this library
would then predict differently and a container would not rebuild.
Test 2: every product that a contracting build could fuse made switchable by a bit of a mask (46 sites), each fused
operation written out as fmaf; greedy search for the mask that reproduces the real laws, on two tensors a type, checked
on the two others.
  Q4_K  no fusion 93.47 % (held-out 96.72 %) -> mask: 100.000 % of 16 384 blocks, held-out 99.988 %
  Q5_K  93.51 % (96.11 %)                     -> 99.994 %, held-out 99.988 %
  Q6_K  99.744 % (99.744 %)                   -> 100.000 %, held-out 100.000 %
  Q3_K  99.402 % (98.926 %)                   -> 100.000 %, held-out 100.000 %
One mask serves the four types (FZ_GCC = 0x49f0001fffeceff). Against my first guess of "everything fusable, left
product of a difference" (97.6 %) three sites differ: sum_l is not fused, and of the scale numerator
sum_w*sum_xl - sum_x*sum_l it is the RIGHT product that is fused.
In the container the mask is a field of the segment ("fz", hex): another build of the quantiser is another number,
not another format. The packer tries the known masks on a tensor's first chunk.
Through the whole container, the same real tensors, byte-identical: Q4_K 4.74 -> 0.04 %, Q5_K 2.97 -> 0.03 %,
Q6_K 7.99 -> 0.03 %, Q3_K 12.43 -> 0.06 % of the tensor (law exact 100.0 %, codes exact 100.00 %).
Speed of the law search alone, Q4_K, 4 laptop threads: plain search 30 MB/s of quant bytes; matrix search with the
mask 15 MB/s, 22 MB/s after skipping steps whose rounding did not change (bit-identical results, checked on real,
random and zero blocks).
Limits: ONE uploader's build (mradermacher), one model; other uploaders (bartowski, unsloth, Apple or MSVC builds)
may fuse other products - the search finds a mask from two tensors in seconds, but each new build must be found once.
Q2_K uses the same routines and the same mask; it has no real fixture yet.

## Whole repositories again, with the mask and Q3_K / Q2_K (written 2026-12-03 03:08, before the run; code 592a41d)
The first whole-repository run (47006235738, matrix search without fusion, Q4_K / Q5_K / Q6_K only) is still running.
Same three cases with this build.
Predictions
1. K-type tensors whose law takes the matrix search: under 0.1 % of themselves (first run: 0.05-0.4 %).
2. cases 6-7: the Q6_K, Q5_K_M, Q5_K_S, Q4_K_M, Q4_K_S, Q3_K_L / M / S and Q2_K files each under 0.5 % of themselves,
   unless a file holds a large share of types without a matrix search yet (Q8_0 is unaffected: its law needs none).
3. whole repository: 5-25 % smaller than the first run's "with the matrix" figure (Q3_K and Q2_K join, the last 5 % of
   Q4_K / Q5_K laws become exact).
4. every file byte-identical; pack and rebuild no slower than the first run by more than 15 %.

## A second uploader: does the mask carry over? (2026-12-03 03:16, laptop; no prediction was written before this check)
bartowski/Qwen2.5-1.5B-Instruct-GGUF: his f16 file, his Q4_K_M / Q5_K_M / Q6_K / Q3_K_M files, his own
Qwen2.5-1.5B-Instruct.imatrix (2.0 MB, 196 tensors); four tensors a type, 8192 blocks each; another model size and other
tensors (feed-forward gate / up, 1536 columns; token embedding) than the first fixtures.
Whole law of a block exact:      plain search | matrix, no fusion | mradermacher's mask | after a search from it
  Q4_K                              0.00 %          95.86 %            99.27 %            100.000 % (held-out 100.000 %)
  Q5_K                              0.00 %          95.70 %            99.29 %            100.000 % (held-out 100.000 %)
  Q6_K                              0.00 %          99.69 %           100.000 %           100.000 %
  Q3_K                              0.00 %          99.57 %           100.000 %           100.000 %
His build differs from mradermacher's at ONE site (site 2, sum_x of the first loop of make_qkx3, not fused).
Cross-check, 32 768 blocks a type: mask A on mradermacher 99.994 / 99.991 % (Q4_K / Q5_K), on bartowski 99.15 / 99.11 %;
mask B on bartowski 100.000 / 100.000 %, on mradermacher 99.29 / 99.33 %; Q6_K and Q3_K 100.000 % everywhere.
So two build profiles cover the two largest importance-matrix publishers for these four types; the packer tries
both on each tensor's first chunk (FZ_TRY in mlcodec/_ggufq.py).
Limits: two uploaders, two models, x86 builds. Not tested: unsloth (matrix shipped in the GGUF matrix format, no
reader yet), Apple / MSVC builds, older quantiser releases (sites 40 and 41 exist for them, never needed so far).

## Static files, IQ4_NL / IQ4_XS, and an old defect (2026-12-03 03:37, laptop; checks made as the findings came, no predictions written first)
Fixtures of a STATIC repository of the same uploader (mradermacher/Qwen2.5-Coder-0.5B-Instruct-GGUF against its own f16,
4 tensors a type) and of the i1 repository as before.
1. IQ4_NL / IQ4_XS (8.15 % of the surveyed GGUF bytes) never had a predicted law: the block scale was kept as it is,
   and that was nearly all their cost (law 9.19 % / 5.37 % of the tensor). Ported ggml's search for them
   (quantize_row_iq4_nl_impl; two more fused sites). Whole law of a block exact: with the matrix 100.000 % of
   262 144 IQ4_NL and 32 768 IQ4_XS blocks; on the static file 99.89 / 99.93 % without fused products, 100.000 %
   with them. My first no-matrix form (first guess only, as ggml's row test function does) reproduced 40 % of the
   static blocks: llama-quantize always runs the 15-candidate search; fixed.
2. Static K-types were not exact either: whole law of a block right for 93.42 % (Q4_K), 69.58 % (Q5_K), 99.79 % (Q6_K)
   of 32 768 blocks. With the same build mask on the plain search (three more sites: 33-35): 100.000 % for all three.
   This is the cause of the "about 1 % of blocks differ when a quant is re-made" left open since round 63b.
3. An old defect, found on the static Q3_K file: the law difference was stored only if every difference fitted 16
   bits; one block whose d has the other sign made the whole tensor's law fall back to raw bytes (6.2 % of the tensor
   although 96 % of the blocks were predicted right). The difference is now taken modulo 2^16 - the reader always
   added modulo 2^16, so the format and older readers are unchanged.
Through the whole container, real tensors, byte-identical (before = the code pushed at 02:23):
  static:  Q4_K 0.18 -> 0.04 %   Q5_K 0.41 -> 0.03 %   Q6_K 0.03 -> 0.03 %   Q3_K 6.24 -> 0.13 %
           IQ4_NL 9.27 -> 0.09 %   IQ4_XS 5.89 -> 0.52 %
  matrix:  IQ4_NL 9.26 -> 0.07 %   IQ4_XS 5.86 -> 0.49 %; and matrix files packed WITHOUT their matrix:
           Q6_K 7.99 -> 2.81 %, Q3_K 12.43 -> 6.92 % (the defect of point 3).
Still open: Q5_0 / Q5_1 / Q8_0 codes (0.3-0.6 % of the tensor: the quantiser rounds with its unrounded scale, we with
the stored 16-bit one); the IQ4_XS codes for the same reason (0.5 %); Q3_K has no fused plain search (96 % exact).

## OUTCOME of the first whole-repository run (47006235738, code 6f62467: matrix search without fused products, Q4_K / Q5_K / Q6_K only; read 2026-12-03 03:39)
72 of 72 files byte-identical. Upstream float outside in all three; "before" = the build of yesterday evening.
  case 5  Qwen2.5-Coder-0.5B i1,  8.57 GB: before 3.85 % | without the matrix 2.16 % | with it 2.04 %   pack 77, rebuild 128 MB/s
  case 6  Qwen2.5-Coder-1.5B i1, 19.27 GB: before 15.66 % | 5.83 % | 5.16 %                              pack 32 (40 without), rebuild 46 MB/s
  case 7  SmolLM2-1.7B i1,       20.12 GB: before 17.57 % | 6.28 % | 5.43 %                              pack 22 (27 without), rebuild 33 MB/s
K-type tensors whose law took the matrix search: Q4_K 0.0-0.2 %, Q5_K 0.0-0.1 %, Q6_K 0.0 % of themselves.
Files (cases 6 / 7): Q4_K_M 4.04 -> 0.55 % / 4.48 -> 0.03 %; Q5_K_M 1.49 -> 0.06 % / 1.52 -> 0.02 %; Q3_K_M 0.52 -> 0.02 % /
0.46 -> 0.00 %; Q6_K 8.01 -> 2.99 % / 7.97 -> 1.69 %.
Predictions: 1. case 5 2.03-2.10 %: YES (2.04). 2. cases 6-7 "35-60 % less with the matrix": NO - 11.5 % and 13.5 % less.
The K-type files did fall under 0.8 % (except Q6_K: its token embedding has no matrix entry), but they were a small part
of what was left. 3. K-type tensors 0.05-0.4 %: YES (0.0-0.2). 4. speed 15-45 % slower: pack 19-20 % slower; identical: YES.
What is left of case 6 (991 MB), from the same output: the three repacked Q4_0_4_4 / _4_8 / _8_8 files 35 % (12.4 % of
themselves each: they hold the Q4_0 file's blocks in another order, and are coded from the float instead of from that
file); the codebook files (IQ1 / IQ2 / IQ3) 40 %; Q2_K 6 %, Q4_0 5 %, Q3_K_L 5 %, IQ4_XS 4 %, Q6_K 4 %.
My mistake again was the composition: I predicted the whole from the part I had just improved.

## Codes with the quantiser's own scale (2026-12-03 03:41, laptop, static file; checked as found)
ggml rounds Q8_0 / Q4_0 / Q4_1 / Q5_0 / Q5_1 codes with its unrounded scale and stores the scale as fp16; our code
prediction divided by the stored fp16 value. Codes exact on the static file (262 144 blocks = 8.4 million codes a type):
  Q8_0 99.2116 % -> 100.0000 %     Q5_1 99.7066 % -> 100.0000 %     Q5_0 99.8635 % -> 99.9836 % -> 100.0000 % with the
  fused x * id + 16.5 of that build.
The new prediction is used block by block only where the scale recomputed from the reference gives exactly the stored
law; the packer picks the arithmetic on a tensor's first chunk (segment field "cq").
Through the whole container, byte-identical: Q8_0 -> 0.02 %, Q5_0 0.31 -> 0.03 %, Q5_1 0.56 -> 0.03 % of the tensor.
Q8_0 alone is 15.7 % of the surveyed GGUF bytes (0.9 % of itself in tonight's whole-file runs).
Not done: the same for files made WITH a matrix (there the Q4_0 / Q5_0 family takes its codes from the search), and
for IQ4_XS (0.5 %).

## Third whole-repository run (written 2026-12-03 03:42, before it; code fee76d3: masks, Q3_K / Q2_K, IQ4 law, plain search with a mask, modulo law differences, the quantiser's own code rounding)
The second run (47009096788: masks, Q3_K / Q2_K) is still in flight; this one holds everything.
  cases 5, 6, 7 as before (i1 repositories, upstream float outside, their imatrix.dat);
  case 8  mradermacher/Qwen2.5-Coder-0.5B-Instruct-GGUF, 13 files, 5.8 GB: STATIC quants, their f16 in the repository;
  case 9  bartowski/Qwen2.5-1.5B-Instruct-GGUF, 24 files, 25.3 GB: another uploader, his f16 and his own matrix in it.
Predictions (composition read from the first run's output this time)
1. case 6: 5.16 % -> 4.2-4.6 %; case 7: 5.43 % -> 4.4-4.8 %. Gone: Q2_K, IQ4_XS, Q3_K_L, most of Q6_K. Left: the three
   repacked Q4_0 files (unchanged, about 40 % of what remains), the codebook files, the matrix-made Q4_0.
2. case 8: every quant file except those with Q3_K under 0.3 % of itself; the whole repository is its f16 seat
   (about 0.99 GB at 75-85 %) plus under 20 MB: 13-15 %. The older build: 14-17 %.
3. case 9: K-type and Q8_0 files under 0.3 % of themselves; the packer picks the second build mask for his Q4_K / Q5_K
   tensors; whole repository 9.5-11.5 % (the f16 seat is 3.09 GB of 25.3).
4. every file byte-identical.

## The 32-weight types made with a matrix: Q4_0, Q5_0, Q4_1, Q5_1 (2026-12-03 03:50, laptop; checked as built)
With a matrix ggml takes the CODES of these types straight from its search (they are not re-rounded against the stored
scale), with weights that use the sum of squares of the whole row of the tensor. Ported (w32_search; row sums in
gq_rowsig). Real tensors of the i1 repository against the upstream float, the repository's matrix, 262 080 blocks
(8.4 million codes) a type (Q4_1: 196 536):
                 law of a block exact            codes exact
  Q4_0   plain   0.71 %  -> matrix + mask A 100.000 %    99.853 % -> 100.0000 %
  Q5_0           1.40 %  -> 100.000 %                    99.736 % -> 100.0000 %
  Q5_1           0.07 %  -> 100.000 %                    99.672 % -> 100.0000 %
  Q4_1           0.01 %  -> 100.000 %                    99.608 % -> 100.0000 %
(without fused products: law 99.3-99.9 %, codes 99.99 %.) Every block of these tensors is rebuilt from the float and
the matrix alone. Through the whole container, byte-identical: Q4_0 6.33 -> 0.04 %, Q5_0 4.91 -> 0.03 %,
Q5_1 7.43 -> 0.03 %, Q4_1 10.58 -> 0.04 % of the tensor. The repacked Q4_0_4_4 / _4_8 / _8_8 types go the same way
(test: a repacked file 8.96 -> 0.29 %).

## Fourth whole-repository run (written 2026-12-03 03:50, before it): cases 6 and 7 with the 32-weight path
The third run (47013804293) has everything except this. From the first run's composition, the Q4_0 file and its three
repacked copies were about 40 % of what was left.
Prediction: case 6 2.4-3.0 %, case 7 2.5-3.1 % (third run predicted 4.2-4.8 %); the four Q4_0 files under 0.3 % of
themselves each; what remains is the codebook files (about four fifths of it). Every file byte-identical.

## Codebook types re-quantised exactly (2026-12-03; probes in research/intcoder/cbx/)
Question: the codebook files were 40 % of what remained of an i1 repository. Can ggml's own quantiser for these types
be run again and give the stored bytes, as for the K types?
Measured on real tensors (mradermacher i1 files of Qwen2.5-Coder-0.5B, the upstream float, the repository's
imatrix.dat; 32 756 blocks a type), whole blocks byte-identical:
| step | IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS | IQ3_S |
|---|---|---|---|---|---|
| port of the routine, levels of make_qp_quants as int, build mask A | 99.805 % | - | - | - | - |
| + levels as unsigned bytes, as ggml keeps them | 100.000 % | 100.000 % | 99.966 % | 99.997 % | 99.982 % |
| + the float tensor through fp16 first | 100.000 % | 100.000 % | 100.000 % | 100.000 % | 100.000 % |
| the same without any fused product | 99.979 % | 98.96 % | 98.10 % | 99.30 % | 99.90 % |
Three causes, each found by reading the blocks that missed:
1. make_qp_quants writes its levels into uint8_t while one weight of a group is negative after the parity flip: the
   level -1 is read back as 255, the starting error is inflated and another starting scale wins (0.2 % of IQ2_XXS
   blocks; the stored block was a candidate my port scored 0.05-0.7 % lower).
2. the fused products of the build (as for the K types).
3. the quantiser read an F16 file of the model: weights near 1e-8 are -0 there and their stored sign is "plus"
   (0.02 % of the weights change, 1-11 blocks of 32 756).
One wrong shortcut of mine, measured: skipping a candidate equal to the one before WITHOUT comparing its on-grid
flags changed 1-3 % of the blocks (the flags of the accepted candidate decide the last pass).
Through the whole container, byte-identical, % of the tensor: IQ2_XXS 18.13 -> 0.01, IQ3_XXS 13.34 -> 0.01,
IQ2_S 10.84 -> 0.01, IQ3_S 9.98 -> 0.01. Speed of the re-quantiser, laptop, 8 threads, MB/s of the quant file:
IQ2_XXS 6-7, IQ2_XS 5-6, IQ2_S 9-12, IQ3_XXS 6, IQ3_S 10 (the older codebook coding rebuilds at 14-24 on the same
files). Not ported: IQ1_S, IQ1_M.

## Fourth whole-repository run (written 2026-12-03 04:23, before it; cases 5, 6, 7, 9 with the exact codebook re-quantiser)
The third run (47013804293) and the W32 run (47014912173) are still in flight; the second (47009096788) gave
case 5 1.96 %, case 6 4.52 %, case 7 4.77 % (K types with masks, no IQ4, no W32).
Predictions (composition from the first run: of case 6's 991 MB left, the codebook files held 40 %, the repacked Q4_0
files 35 %; IQ1_S and IQ1_M, not ported, are about 180 MB of the codebook part)
1. case 6: 1.3-1.9 % of 19.27 GB; case 7: 1.3-2.0 %; case 5: 0.9-1.3 %.
2. the eight IQ2 / IQ3 files of each i1 repository under 1 % of themselves; IQ1_S / IQ1_M unchanged (20-25 %).
3. case 9 (bartowski, his matrix, his build): his IQ2 / IQ3 files also under 1 % (the routine has no site of the one
   that differs between the two builds).
4. speed, 4 server cores: pack 8-14 MB/s and rebuild 9-16 MB/s for cases 6 and 7 (21 / 38 and 14 / 24 before): the
   quantiser runs again for a third of the bytes.
5. every file byte-identical.
Decision rule: all identical and prediction 1 holds -> exact re-quantisation stays the default of laws="predict"
(laws="fast" does not use it) and the branch is pushed to dev; rebuild under 10 MB/s -> speed of the neighbour
search is the next work item.

## Speed of the exact re-quantiser (2026-12-03 04:25-04:32, laptop; cbxspeed.py, cbxcnt.py, cbxprof.py, cbxsame.py)
Expectation written before the change: "the neighbour distances are the bulk (10-24 thousand a block); keeping the
coefficients Q = sum w q^2, P = sum w q x per lattice point makes a new scale cost one multiply-add a neighbour:
about 3 times faster". Measured, one thread, MB/s of the quant file:
| | IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS | IQ3_S |
|---|---|---|---|---|---|
| neighbours as vector lanes | 1.09 | 0.99 | 2.21 | 1.04 | 1.78 |
| + coefficients kept, rounding of a sub-block in one loop | 1.50 | 1.12 | 2.97 | 1.15 | 1.96 |
1.1-1.4 times, not 3: the expectation FAILED. Cause, from the cycle counters: the search is still 63-79 % of the
time, 116 cycles a search for IQ3_XXS (8 neighbours a list) and 220 for IQ2_XXS (28); the lists are short, so the
fixed work of a search (the bound, two scans, a new lattice point's coefficients at n x 8 operations) is as large as
what was saved. Compiler flags (-O3, -mavx2) change nothing (checksums equal). ggml's own quantiser is this slow for
these types; running it again cannot be much faster than it.
Exactness of the shortcut: against the plain search (gz bit 62) 0 of 1 103 340 blocks differ (five real fixtures with
three masks each, and 18 random or degenerate input sets a type); the comparison is now in tests/test_ggufq_c.py.
Whole-library speed, laptop, 8 threads: IQ2_XXS 6.6, IQ2_XS 5.0, IQ2_S 10.5, IQ3_XXS 5.0, IQ3_S 8.7 MB/s.

## The matrix files repositories ship today are GGUF files (2026-12-03 04:50; imx_format_survey.py; checked as found, no prediction written first)
Survey of the 12 most recently changed GGUF repositories of four uploaders: bartowski 10 with a matrix file, all GGUF
format; unsloth 3, all GGUF format; mradermacher 1 (an i1 repository), GGUF format; lmstudio-community none.
14 of 14 matrix files are GGUF files; the legacy reader alone would have used none of them.
Reader added (mlcodec/imatrix.py, from llama.cpp's common/imatrix-loader.cpp and tools/quantize/quantize.cpp):
tensors <name>.in_sum2 and <name>.counts, value = sum / (float)lround(count), 1 where the count is not positive.
Real check, a repository of 2026-11-29 (bartowski/THUSI-Lab_GameDojo-4B-GGUF, architecture qwen35, its own
bf16 file as the float, its GGUF matrix; four tensors a type, 32 760 blocks):
| | fused build A | no fused product | no fused product, through fp16 |
|---|---|---|---|
| IQ2_S (file IQ2_M), blocks missed | 256 | **0** | 9 |
| IQ3_XXS, blocks missed | 135 | **0** | 1 |
So this uploader's current build fuses nothing and reads the float as it is: a third build, already among the three
the packer tries. The port follows the 2024 source; the 2026 source (neighbour cache, skipped repeated candidate in
the IQ2_XXS routine) gives the same bytes on these tensors.

## A repository of 2026 as it is shipped today (written 2026-12-03 04:52, before the run; case 10, code ec21c5d)
bartowski/fabriciocarraro_LFM3-1.7B-BR-GGUF: 23 GGUF files, 26.6 GB, architecture lfm3 (not one of the three models
used so far), its bf16 file (3.47 GB) and its GGUF-format matrix in the repository; no outside file is named.
File types listed before the run: IQ2_M, Q2_K, IQ3_XXS, IQ3_XS, IQ3_M, Q3_K_S/M/L, IQ4_XS, IQ4_NL, Q4_0, Q4_1,
Q4_K_S/M/L, Q5_K_S/M, Q6_K_S, Q6_K, Q6_K_L, Q8_0, bf16.
Predictions
1. whole repository 10.5-12.5 % of raw, of which the bf16 file (13.0 % of the bytes, stored at 75-85 % of itself) is
   10-11 points: every quant file together under 1.5 % of the repository.
2. each quant file under 1 % of itself, except files with tensors whose matrix entry does not fit a row (an
   architecture with 3-dimensional tensors) - those fall back to the plain search.
3. the packer picks "no fused product" for this build; every file byte-identical.
4. speed, 4 server cores: pack 15-30 MB/s, rebuild 20-45 MB/s (4 of 22 quant files are codebook files).
If 1 fails by more than 2 points: read which type holds the bytes; that type is the next work item.

## OUTCOMES of the second and third whole-repository runs (read 2026-12-03 04:30-04:55; tables in imx_results/run2, run3)
Second run (47009096788, code 592a41d: masks, Q3_K / Q2_K), 72 of 72 files byte-identical:
| prediction | measured |
|---|---|
| 1. K-type tensors under 0.1 % of themselves | Q4_K_M 0.03, Q5_K_M 0.02, Q3_K_L 0.03, Q2_K 0.04 % of the file: holds |
| 2. every K file under 0.5 % | holds except Q6_K: 2.32 % (FAILED for that file; the cause was not measured - the later code gives 0.20 % here and 0.02 % for bartowski's file) |
| 3. whole repository 5-25 % smaller than the first run | case 6 5.16 -> 4.52 (-12 %), case 7 5.43 -> 4.77 (-12 %): holds; case 5 2.04 -> 1.96 (-4 %): just short |
| 4. byte-identical, speed within 15 % | identical; pack 72 / 21 / 14, rebuild 134 / 38 / 24 MB/s |
Third run (47013804293, code fee76d3), 109 of 109 files byte-identical:
| | predicted | measured | speed pack / rebuild MB/s |
|---|---|---|---|
| case 5 (i1, 8.57 GB) | - | 3.85 -> **1.29 %** | 62 / 137 |
| case 6 (i1, 19.27 GB) | 4.2-4.6 % | **3.76 %** (better than the range) | 12 / 31 |
| case 7 (i1, 20.12 GB) | 4.4-4.8 % | **4.03 %** (better than the range) | 16 / 35 |
| case 8 (static, 5.75 GB) | 13-15 % (older build 14-17) | **14.60 %** (older 15.08): holds | 61 / 160 |
| case 9 (bartowski, 25.28 GB) | 9.5-11.5 % | **11.07 %** (15.32 before): holds; his f16 file alone is 10.34 points | 21 / 51 |
Why 6 and 7 came out better than the range: the files I had counted as unchanged moved too - Q6_K 2.32 -> 0.20 %,
IQ4_XS 4.49 -> 0.35 %, and the repacked Q4_0 files 12.37 -> 10.00 % (codes with the quantiser's own rounding).
First case of the fifth run (47019411788, code f979c83, exact codebook re-quantiser + 32-weight path; table in
imx_results/run5): case 5 **0.56 %** (predicted 0.9-1.3 %: better), 24 of 24 byte-identical, pack 25, rebuild 56 MB/s
(the third run: 62 / 137 - the quantiser runs again). Every IQ2 / IQ3 tensor group at 0.0 % of itself.
What was left of case 5, read from its table (48 MB): the three repacked Q4_0 files, 35 MB. Cause: their reference
was a Q8_0 or Q6_K tensor INSIDE the repository, not the outside float - the "which reference is closer" question was
asked for plain types only, so the matrix search was never tried for them. Fixed (test: 7.59 % without the fix,
0.27 % with it). The rest: IQ1_S / IQ1_M (not ported) 9 MB.

## Sixth whole-repository run (written 2026-12-03 04:57, before it; cases 5, 6, 7, 9, 11; repacked tensors take the outside float)
case 11 = case 9 with the upstream weights named as well (Qwen/Qwen2.5-1.5B-Instruct).
Predictions
1. case 5: 0.13-0.20 %; case 6: 0.55-0.75 %; case 7: 0.5-0.8 % (what is left: IQ1_S and IQ1_M at 20-25 % of
   themselves, about 110 MB of case 6; Q6_K and IQ4_XS tensors a few MB).
2. case 9: 10.35-10.5 % - his f16 file (stored at 84.5 % of itself) and almost nothing else.
3. case 11: 0.1-0.4 % of 25.28 GB, if his f16 file is the upstream bf16 weights cast to fp16; if it is not, about 10 %.
4. every file byte-identical; pack 8-20 MB/s, rebuild 12-30 MB/s for cases 6, 7.

## IQ1_S and IQ1_M re-quantised exactly (2026-12-03 05:04, laptop; iq1search.py; expectation written in the plan before the port: "exactness uncertain - qsort ties, many fusable forms; 1-1.5 h")
Port of quantize_row_iq1_s_impl and quantize_row_iq1_m_impl (2024 source), ties of the sort kept in index order.
Real tensors (mradermacher i1 files of Qwen2.5-Coder-0.5B, upstream float, imatrix.dat), 32 756 blocks a type:
| | IQ1_S missed | IQ1_M missed |
|---|---|---|
| no fused product | 6 | 5 |
| every site fused, split sums as fma(c, x2, fma(a, x0, b x1)) (my first guess of the form) | 5 | 0 |
| split sums as fma(c, x2, fma(b, x1, a x0)) (found by the search), the other sites fused | **0** | **0** |
One mask serves both (gz 7ff51fff). The stable-sort assumption holds on these files. Through the whole container,
byte-identical: IQ1_S 20.45 -> 0.02 %, IQ1_M 23.49 -> 0.01 %, IQ2_XS 17.28 -> 0.01 % of the tensor.
Speed, laptop, 8 threads: IQ1_S 4.6, IQ1_M 3.1 MB/s of the quant file (IQ1_M: ggml scores 153 splits a sub-block,
each by summing its weights again; the port keeps the running sums of two of the three runs, same additions).
All seven codebook types are now reproduced.

## Seventh whole-repository run (written 2026-12-03 05:04, before it; cases 5, 6, 7, 11 with IQ1_S / IQ1_M re-quantised too; code 224b184)
The sixth run (47023911088, without IQ1) is in flight; its predictions stand as written.
Predictions
1. case 5: 0.03-0.08 %; case 6: 0.03-0.10 %; case 7: 0.03-0.12 % of raw (before tonight 3.85 / 15.66 / 17.57 %).
   What should be left: Q6_K tensors predicted from a Q6_K seat inside (0.2 %), IQ4_XS codes (0.3-0.5 % of those
   tensors), headers, the matrix file itself (a few MB), patch lists.
2. case 11 (bartowski with the upstream weights named): 0.05-0.3 %, if his f16 file is the upstream weights cast.
3. every file byte-identical.
4. speed, 4 server cores, cases 6 and 7: pack 6-15 MB/s, rebuild 10-25 MB/s (10 of 24 files are codebook files, two of
   them IQ1 at about 1-2 MB/s a core).
If a case is above its range: read its table for the type that holds the bytes.

## A third uploader: unsloth (2026-12-03 05:08, laptop; unsearch.py, undiag.py; no prediction was written before this check)
unsloth/Qwen3.5-0.8B-GGUF (one of the 13 benchmark repositories) ships its matrix, imatrix_unsloth.gguf_file (GGUF
format, 186 tensors). Its real codebook tensors (four a type, 32 768 blocks, float from the repository) re-quantised:
| | missed, no fused product | missed, build A | best mask found by the search |
|---|---|---|---|
| IQ2_XXS | 7 (99.979 % exact) | 8 | 7 |
| IQ3_XXS | 251 | 250 | 243 |
| IQ3_S | 224 | 222 | 222 |
| IQ2_S | 656 (98.0 %) | 688 | 656 |
No mask removes the misses: fused products are NOT the cause here. In a missed block 1-2 bytes differ (median); for
IQ3_S 99 of 224 misses are the block scale alone, one fp16 step up or down. So an input of the search differs
slightly for this uploader - the matrix values, the float, or the constant the scale is multiplied by - and which one
is NOT found yet. The patch list absorbs it: about 2 % of the blocks, a few bytes each.
(The IQ1 fixtures on disk are another model's; their result with this matrix means nothing.)

## The unsloth benchmark repository with its matrix (written 2026-12-03 05:08, before the run; case 12)
unsloth/Qwen3.5-0.8B-GGUF, 25 files, 14.08 GB, upstream Qwen/Qwen3.5-0.8B named, its own matrix file.
Benchmark figure with tonight's code but no matrix: 1.28 % of raw (9.32 % without upstream).
Predictions: 1. whole repository 0.2-0.5 % of raw. 2. matrix-made tensors 0.1-0.6 % of themselves (not 0.01 %:
the unexplained 1-2 % of blocks). 3. every file byte-identical. 4. pack 10-25 MB/s, rebuild 20-50 MB/s on 4 cores.

### unsloth, one hypothesis tested and my run that failed (2026-12-03 05:12-05:14)
Hypothesis: the miss counts on unsloth's tensors (IQ2_XXS 7, IQ3_XXS 251, IQ2_S 656) are those of a last-bit change
(the same data type gives 7 / 228 / 629 between a fused and an unfused build), so its matrix values may have passed
through the legacy file format (value * calls stored, / calls on reading). Tested (unlegacy.py): 8 ways of forming
the value (through 79, 80, 81, 160 calls, reciprocal, double division, count as chunks * size) all leave 645-700 and
245-270 blocks missed. FAILED: the cause is a last-bit difference somewhere, but not this one. Not found.
Run 47025402449 (case 12) stopped in 5 minutes: my job asked the upstream repository for "model.safetensors"; its
file is "model.safetensors-00001-of-00001.safetensors". I had not listed the upstream's files before the run (the
recorded lesson, again). The job now takes every safetensors file of the upstream; checked on all five upstreams.
Packer: a first look at 256 blocks before the 2048-block sample, so a codebook tensor made from another float costs
about 0.05 s instead of 0.4 s to turn away.

### unsloth, second hypothesis: the sums are added in another order (2026-12-03 05:15; unorder.py)
In 99 IQ3_S blocks only the block scale differs, by one fp16 step. With the FILE's rows, signs and multipliers the
refit sums were recomputed seven ways (one accumulator, 4 / 8 / 16 vector lanes with two ways of the last additions,
double precision): the stored d comes back in 0-2 of the 99 blocks, and all 400 control blocks keep theirs.
FAILED too, and it bounds the cause: re-ordering moves the scale by a few float steps, the stored d needs about ten
times more (a scale change near 1.5e-6 relative). So an INPUT of unsloth's quantiser differed from ours by roughly
1e-5 relative: the matrix it used is not bit-for-bit the file it ships (a second calibration run would do that), or
its float was not this one. Nothing in the repository can settle which. Left as: 98-99.98 % of blocks exact for
this uploader, the rest in the patch list.

## OUTCOME of the fourth run (47014912173, code e20132d: the 32-weight path; read 2026-12-03 05:18; tables in imx_results/run4)
72 of 72 files byte-identical. case 5 0.83 %, case 6 **3.49 %** (predicted 2.4-3.0 %: FAILED), case 7 **3.73 %**
(predicted 2.5-3.1 %: FAILED); pack 27 / 11 / 9, rebuild 66 / 28 / 21 MB/s.
Cause, measured in the run's table: the plain Q4_0 file fell as predicted (5.51 -> 0.02 % of itself), the three
repacked files did not move (10.00 % each, 280 MB = 1.45 points of case 6). They were coded against a quant inside
the repository, so the matrix search never ran for them - the defect found in the fifth run's table and fixed in
7b0813a. Without them the figures are inside the predicted ranges.

## A side check that failed: is an official fp16 GGUF a finer copy of the published weights? (2026-12-03 05:18; f16_vs_bf16_probe.py)
Qwen/Qwen2.5-1.5B-Instruct-GGUF holds 2.1 of the 21.3 GB left in the benchmark, nearly all of it its fp16 file, of
which only 115 of 339 tensors pair with the upstream safetensors. Idea: the fp16 file was made from a finer master and
the published bf16 weights are its rounding, so fp16 = bf16 + 3 known-position bits.
Measured on three tensors: no. The values are another set of weights - correlation 0.99, but blk.0.ffn_down is about
half the upstream tensor (ratios 0.49-0.62) and no value is equal or within one bf16 step. Nothing exact to gain.
(My probe's first figure, "entropy of the code difference 0.05 bits", was an artefact: I clipped the differences
to +-64 and nearly all of them fell on the clip. The values printed next to each other showed it.)

### Speed, a second attempt that gave nothing (2026-12-03 05:21-05:24; cbxprof2.py)
Expectation: "a new lattice point costs n x 8 multiplications to build its coefficients; tables of w v^2 and w x v
for each weight and level turn that into additions: 1.5-1.8 times faster". Measured, one thread: IQ2_XXS 1.50 -> 1.36,
IQ2_XS 1.12 -> 1.06, IQ3_XXS 1.15 -> 1.14, IQ3_S 1.96 -> 1.88 MB/s: nothing (noise). Reverted.
Then counted instead of guessing (per search, cycle counters, each section carries about 40 cycles of the counter
itself): a new lattice point in only 16-23 % of searches; 8-59 neighbours a list; 1.01-1.05 neighbours left inside
the bound (more than one in 1.3-4.6 % of searches, so the float search almost never runs); the bound, the
coefficients and the scores each take a few tens of cycles. No part is large any more: the time is spread over the
bound, the scores, the rounding, the table lookups (the neighbour tables are 0.3-3 MB, outside the first cache) and
the candidate bookkeeping. Two guesses of mine about the bottleneck were wrong in a row; the counters are the
tool. Speed left as it is: 1.1-3.0 MB/s a thread, 3-10 MB/s on 8 laptop threads.

## First cases of the sixth and seventh runs (read 2026-12-03 05:24; tables in imx_results/run6, run7)
case 5 = mradermacher/Qwen2.5-Coder-0.5B-Instruct-i1-GGUF, 24 files, 8.57 GB, upstream float and imatrix.dat named.
| run | code | predicted | measured | pack / rebuild, 4 cores |
|---|---|---|---|---|
| before tonight | c1cc689 | - | 3.85 % | 81-129 MB/s pack |
| 3 | K types, IQ4, masks | - | 1.29 % | 62 / 137 MB/s |
| 4 | + 32-weight types | - | 0.83 % | 27 / 66 |
| 5 | + five codebook types re-quantised | 0.9-1.3 % | 0.56 % | 25 / 56 |
| 6 | + repacked tensors take the outside float | 0.13-0.20 % | **0.15 %**: holds | 20 / 51 |
| 7 | + IQ1_S, IQ1_M | 0.03-0.08 % | **0.05 %**: holds | 20 / 48 |
Every run: 24 of 24 files byte-identical. The container of run 7 is 4.3 MB for 8.57 GB of files.
What is left in it: the first file's header and tokenizer tables (Q6_K file 0.35 % of itself = 1.8 MB), about 0.07 MB
a file of headers, IQ4_XS tensors at 0.5 % of themselves (0.28 MB), the matrix file. No tensor type is above 0.5 %.

## Two more benchmark repositories with their matrix (written 2026-12-03 05:25, before the run; cases 13, 14; code a623368)
bartowski/Qwen2.5-0.5B-Instruct-GGUF (24 files, 9.85 GB) and bartowski/SmolLM2-360M-Instruct-GGUF (23 files, 6.48 GB),
files listed before the run: no IQ1 / IQ2_XXS files; IQ2_M, IQ3_M, IQ3_XS, IQ4_XS, K types, Q4_0 and its repacked
copies, Q8_0, f16; matrix file in the legacy format; upstream model.safetensors.
Benchmark figures with upstream named and no matrix: 0.70 % and 0.87 %.
Predictions: 0.03-0.10 % each; every file byte-identical; the packer picks build B for the K types.

## IQ4_NL and IQ4_XS as whole blocks (2026-12-03 05:32, laptop; iq4check.py)
Reason: in the i1 repository at 0.05 % the IQ4_XS tensors (0.5 % of themselves) were the largest tensor item left.
Read in the 2024 source: the codes are the table values nearest to x / (d l) with the UNROUNDED d of the search; the
packer predicted them with the stored fp16 d. Expectation written before the check: "law already exact, so the
whole block should come back for 99.9 %+".
Measured, whole blocks byte-identical: matrix-made (mradermacher i1) IQ4_NL 0 of 262 080 missed, IQ4_XS 0 of 32 756;
static files (no matrix) IQ4_NL 0 of 262 080, IQ4_XS 0 of 32 756 (with either fused build; 28-364 missed without
fused products); unsloth IQ4_XS with its matrix 43 of 32 768 missed (99.87 %). Through the container: IQ4_XS
0.49 -> 0.01 % of the tensor (matrix), 0.52 -> 0.01 % (static); IQ4_NL 0.07-0.09 -> 0.00 %. 41-54 MB/s on 8 threads.
A defect of mine on the way, caught by an existing test: the new call overwrote the dictionary the older path
writes its costs into (TypeError on any tensor the re-quantiser turned away).

## Final run of the night on one code version (written 2026-12-03 05:32, before it; code dd127c6; cases 5-14)
Everything built tonight in one build: K types, IQ4 whole blocks, 32-weight types, all seven codebook types, repacked
tensors against the outside float, both matrix formats, the 256-block first look.
Predictions (the earlier runs of each case are the reference)
1. case 5: 0.04-0.05 %. cases 6, 7, 11: the seventh run's figures less 0.01-0.02 points (IQ4_XS).
2. case 8 (static repository, 14.60 %): 14.45-14.60 % - only its IQ4_XS file moves (0.5 % of itself -> 0.01 %).
3. case 9 (bartowski, nothing named outside): 10.35-10.5 %. cases 10, 12, 13, 14: as predicted in their own sections.
4. every file byte-identical.

### Fifth run, case 6 (read 2026-12-03 05:34; imx_results/run5/result-6.txt)
mradermacher/Qwen2.5-Coder-1.5B-Instruct-i1-GGUF, 19.27 GB: 15.66 % -> **2.06 %**, 24 of 24 byte-identical; pack 11,
rebuild 22 MB/s on 4 cores. Predicted 1.3-1.9 %: just above the range, FAILED narrowly. Cause read from the table:
the three repacked Q4_0 files stayed at 10.00 % of themselves (280 MB, 1.45 points - the reference defect fixed in
7b0813a after this run started) and IQ1_S / IQ1_M (107 MB, not ported in this build). Everything else: 0.05 points.
Speed prediction (rebuild 9-16 MB/s): measured 22, better.

### OUTCOME, cases 13 and 14 (run 47027583939, code a623368; read 2026-12-03 05:37; imx_results/run_bb13)
| | benchmark figure, upstream named, no matrix | predicted with the matrix | measured | pack / rebuild, 4 cores |
|---|---|---|---|---|
| bartowski/Qwen2.5-0.5B-Instruct-GGUF, 24 files, 9.85 GB | 0.70 % | 0.03-0.10 % | **0.04 %**: holds | 50 / 103 MB/s |
| bartowski/SmolLM2-360M-Instruct-GGUF, 23 files, 6.48 GB | 0.87 % | 0.03-0.10 % | **0.04 %**: holds | 24 / 70 MB/s |
47 of 47 files byte-identical. Largest items left: his f16 file against the upstream weights (0.16 % and 0.07 % of
itself), IQ4_XS tensors at 0.5 % of themselves (this build predates the IQ4 whole-block path).

## OUTCOME of the fifth run (47019411788, code f979c83; read 2026-12-03 05:45; imx_results/run5) - and a defect it found
| | predicted | measured | pack / rebuild |
|---|---|---|---|
| case 5 | 0.9-1.3 % | 0.56 %: better | 25 / 56 MB/s |
| case 6 | 1.3-1.9 % | 2.06 %: just above (repacked files, see above) | 11 / 22 |
| case 9 (bartowski, nothing outside) | his IQ2 / IQ3 files under 1 % | 15.32 -> **10.37 %**; IQ2_M, IQ3_M, IQ3_XS all under 0.05 % of themselves: holds; left: his f16 file (84.48 % of itself = 10.34 points) and IQ4_XS 0.28 % | 15 / 32 |
| case 7 | 1.3-2.0 % | **the rebuild stopped**: "container: bad re-quantised segment" | - |
The defect (mine): SmolLM2's upstream safetensors hold some tensors with their rows in another order, so the segment
carries the stored row order (field "pm"); the check I wrote for re-quantised segments refused that field. The
reader itself handles it. Nothing wrong was written or rebuilt - the reader refused its own container. Fixed (the
field is allowed), with a test that reproduces the refusal without the fix. No earlier test had a codebook tensor
against a row-permuted float: the fixtures all came from one model family whose rows are in place.
The sixth, seventh and final runs were started before this fix: their case 7 will stop the same way; case 7 is run
again on the fixed build.

### OUTCOME, case 12: the unsloth benchmark repository with its matrix (run 47026146749, code a623368; read 2026-12-03 05:57)
unsloth/Qwen3.5-0.8B-GGUF, the 22 model files (13.26 GB; the job leaves the mmproj files out), upstream weights and
its imatrix_unsloth.gguf_file named: before tonight 4.35 % -> tonight's code without the matrix 1.35 % -> with it
**0.16 %**. Predicted 0.2-0.5 %: a little better than the range. 22 of 22 byte-identical; pack 11, rebuild 32 MB/s.
Every file costs 0.10-0.25 % of itself, where bartowski's and mradermacher's cost 0.00-0.05 %: the unexplained 1-2 %
of blocks of this uploader, kept as patches (IQ4_XS 0.7 % of itself in this build, before the whole-block path).
241 of 320 tensors paired with the upstream file; the others use the repository's own BF16 file.

## OUTCOME of the sixth run (47023911088, code 7b0813a: repacked tensors against the outside float, no IQ1 yet; read 2026-12-03 06:25; imx_results/run6)
| | predicted | measured | pack / rebuild, 4 cores |
|---|---|---|---|
| case 5 (i1, 8.57 GB) | 0.13-0.20 % | 0.15 %: holds | 20 / 51 MB/s |
| case 6 (i1, 19.27 GB) | 0.55-0.75 % | **0.61 %**: holds (15.66 before tonight) | 8 / 16 |
| case 9 (bartowski, nothing outside, 25.28 GB) | 10.35-10.5 % | 10.37 %: holds | 16 / 34 |
| case 11 (the same repository, upstream weights named too) | 0.1-0.4 % if his f16 is the upstream cast | **0.04 %**: better; his f16 file is 0.05 % of itself, 338 of 338 tensors paired | 16 / 34 |
| case 7 | 0.5-0.8 % | stopped at the rebuild (the row-order check, fixed in 8ed144b) | - |
96 of 96 files byte-identical in the four cases that ran. A repository of 24 GGUF files and 25.28 GB is a
container of about 10 MB when the model's own safetensors file and its matrix are named.

### OUTCOME, case 10: a repository of 2026 as shipped (run 47023217939, code ec21c5d; read 2026-12-03 06:26; imx_results/run_gg10)
bartowski/fabriciocarraro_LFM3-1.7B-BR-GGUF, 23 files, 26.59 GB, nothing named outside, its GGUF-format matrix:
before tonight 14.70 % -> without the matrix 10.61 % -> **8.67 %**; 23 of 23 byte-identical; pack 11, rebuild 21 MB/s.
| prediction | measured |
|---|---|
| 1. whole 10.5-12.5 %, the bf16 file 10-11 points, every quant file together under 1.5 % | 8.67 %: below the range - the bf16 file is stored at 66.1 % of itself (I assumed 75-85 %) = 8.62 points; the 21 quant files together about 0.04 points: holds with room |
| 2. each quant file under 1 % of itself | every tensor group 0.0-0.4 % of itself (IQ4_XS 0.4 in this build): holds; no tensor fell back for a matrix that does not fit |
| 3. "no fused product" picked; byte-identical | byte-identical; (the picked mask is in the container, not printed by the job) |
| 4. pack 15-30, rebuild 20-45 MB/s | 11 / 21: pack slower than the range |
A third model architecture, a build of November 2026 and the GGUF matrix format all work unchanged.
Seen in the table: the matrix file is stored twice - as one of the repository's files (3.0 MB) and as the container's
own copy (2.6 MB). 2.6 MB is a fifth of everything outside the bf16 file. Not fixed tonight (the reader would have
to rebuild that file before the others); written into the open items.

## OUTCOME of the seventh run (47024830601, code 224b184: all seven codebook types; read 2026-12-03 06:49; imx_results/run7)
| | predicted | measured | pack / rebuild, 4 cores |
|---|---|---|---|
| case 5 (i1, 8.57 GB) | 0.03-0.08 % | 0.05 %: holds | 20 / 48 MB/s |
| case 6 (i1, 19.27 GB) | 0.03-0.10 % | **0.06 %**: holds (15.66 % before tonight) | 7 / 13 (predicted 6-15 / 10-25: holds) |
| case 11 (bartowski, upstream named, 25.28 GB) | 0.05-0.3 % | 0.04 %: a little better | 21 / 41 |
| case 7 | 0.03-0.12 % | stopped at the rebuild (row-order check; fixed, rerun in flight) | - |
72 of 72 files byte-identical. In case 6 the IQ1_S tensors cost 0.3 % of themselves (0.0 % in case 5). Read from the table, not a missed block:
136 of the 137 IQ1_S tensors use the outside float and cost 0.0 %; one tensor of 2.7 MB has no upstream pair, is
coded against a Q6_K tensor inside the repository the older way and costs 24 % of itself. (My first note here said
"some blocks are not reproduced" - written before reading the table, and wrong.)

### OUTCOME, case 7 on the fixed build (run 47030525584, code 8ed144b: everything incl. IQ4 whole blocks; read 2026-12-03 07:05)
mradermacher/SmolLM2-1.7B-Instruct-i1-GGUF, 24 files, 20.12 GB: before tonight 17.57 % -> **0.03 %** (predicted
0.03-0.12 %: holds); 24 of 24 byte-identical; pack 10, rebuild 18 MB/s. The rebuild that stopped three times now
passes: the row-order field was the cause. Largest file left: Q6_K 0.10 % of itself.

## OUTCOME of the final run of the night (47028519723, code dd127c6, one build for every case; read 2026-12-03 07:15; imx_results/run_final)
| case | repository | GB | before tonight | predicted | measured | pack / rebuild MB/s, 4 cores |
|---|---|---|---|---|---|---|
| 5 | mradermacher Qwen2.5-Coder-0.5B i1, upstream + matrix | 8.57 | 3.85 % | 0.04-0.05 % | **0.04 %** | 22 / 49 |
| 6 | mradermacher Qwen2.5-Coder-1.5B i1, upstream + matrix | 19.27 | 15.66 % | 0.04-0.05 % | **0.04 %** | 7 / 13 |
| 7 | mradermacher SmolLM2-1.7B i1, upstream + matrix | 20.12 | 17.57 % | 0.03-0.12 % | stopped here (build before the row-order fix); **0.03 %** on 8ed144b | 10 / 18 |
| 8 | mradermacher Qwen2.5-Coder-0.5B static, nothing outside | 5.75 | 15.08 % | 14.45-14.60 % | 14.59 % | 59 / 138 |
| 9 | bartowski Qwen2.5-1.5B, nothing outside | 25.28 | 15.32 % | 10.35-10.5 % | 10.36 % | 17 / 34 |
| 10 | bartowski LFM3-1.7B-BR (2026-11), nothing outside | 26.59 | 14.70 % | as its own section | 8.66 % | 15 / 25 |
| 11 | bartowski Qwen2.5-1.5B, upstream + matrix | 25.28 | 4.98 % | run 7 less 0.01-0.02 | **0.03 %** | 18 / 35 |
| 12 | unsloth Qwen3.5-0.8B, upstream + matrix | 13.26 | 4.35 % | 0.2-0.5 % | **0.15 %** | 14 / 36 |
| 13 | bartowski Qwen2.5-0.5B, upstream + matrix | 9.85 | 1.32 % | 0.03-0.10 % | **0.04 %** | 33 / 79 |
| 14 | bartowski SmolLM2-360M, upstream + matrix | 6.48 | 1.30 % | 0.03-0.10 % | **0.04 %** | 23 / 66 |
201 of 201 files byte-identical in the nine cases that ran; every prediction for this run held.
Over the night's whole-repository runs (12 runs): 882 files rebuilt and compared by sha256, none different; three
rebuilds refused to start (one defect of the reader's check, fixed).

## Speed against ggml's own quantiser (prediction written 2026-12-03 10:25, before the measurement)
Why: ggufpacker (PRIOR_ART_gguf_recipe.md) regenerates by calling llama-quantize, so the fair baseline for "speed" is
ggml's routine on the same blocks, one thread, not our K-type speed. I wrote "slower than theirs" from our i1 rows
(7-18 MB/s) against their bartowski row - different files, not a comparison.
What is run: tag b4100 ggml-quants.c compiled with zig (-O3, native), quantize_iq2_xxs / iq2_xs / iq3_xxs / iq3_s with
the matrix on the 4096 real blocks cbxspeed.py uses; the port on the same blocks, same thread count (1).
Prediction: the port is 1-3 times FASTER than ggml on IQ2 / IQ3 types (its neighbour search is the coefficient form):
65 %. Port slower than 0.7 x ggml: 15 %.
Decision: port >= ggml -> speed is not a weakness against the published tool; more speed then only from lanes over
the scale candidates (AVX2, same operation order in each lane), predicted 2-3 x, and only if she wants it.
Port slower -> read what ggml does that the port does not.

### Cheap levers: build flags, plain neighbour search for IQ3 (prediction written 10:43, before the runs)
a. -O3 instead of -O2 (contraction off, no fast-math): within +-5 % on every type. 70 %.
b. -O3 -march=x86-64-v3: +5-15 % on most types, no type above +25 % (the float sums may not be reordered, so the
   compiler cannot vectorise them). 60 %. Bytes (crc of the output) unchanged under every flag set: 90 %.
c. IQ3_XXS / IQ3_S run at 0.64-0.74 x ggml while the IQ2 types are at 1.0-1.8 x. Guess: the coefficient form of the
   neighbour search costs more than it saves on the 4-weight lattices of IQ3 (short lists); the plain search (test
   bit 62) is faster there by 20-50 %. 45 %.

### Verifier on honest fixtures (prediction written 10:46, before verifier_fixture.py runs)
Share of real blocks that are an exact derivation (law and codes re-computed, one build class a fixture):
codebook types and IQ4 of mradermacher / bartowski: 100 % (known from the night). K types made with a matrix (Q3_K-Q6_K,
K_ and B_ fixtures): 97-99.9 %, NOT 100 % - their tensors still cost 0.03-0.06 % of themselves. All K fixtures >= 99 %:
50 %. unsloth 98-99.98 %. Tamper test (one bit in 5 blocks): names exactly those blocks - true by construction, it
tests the plumbing only.
What it decides: a type at 100 % gives a pass / fail verdict; a type below 100 % on honest files leaves blocks a
verifier cannot tell from tampering, and Q4_K_M is the most downloaded file type.

### Outcome: speed against ggml's own quantiser (measured 2026-12-03 10:27-10:43; research/intcoder/cbx/refspeed.py)
Reference: tag b4100 ggml-quants.c, zig cc -O3 -march=native, four builds (default contraction / -ffp-contract=off,
each with the C library's qsort and with a stable sort). One laptop thread, 4096 real blocks a type, MB/s of the quant
file, ggml / port, and port as a multiple of ggml (range over the four runs):
| type | ggml | port | port / ggml |
|---|---|---|---|
| IQ2_XXS | 1.01-1.07 | 1.19-1.29 | 1.14-1.21 |
| IQ2_XS | 0.55-0.59 | 0.96-1.06 | 1.67-1.79 |
| IQ2_S | 2.58-2.73 | 2.38-2.65 | 0.91-1.03 |
| IQ3_XXS | 1.37-1.46 | 0.92-1.01 | 0.64-0.74 |
| IQ3_S | 2.27-2.45 | 1.67-1.78 | 0.71-0.74 |
| IQ1_S | 1.27-1.41 | 1.18-1.35 | 0.84-1.05 |
| IQ1_M | 0.36-0.37 | 0.64-0.70 | 1.76-1.96 |
Prediction "port 1-3 x faster on IQ2 / IQ3: 65 %": FAILED for IQ3 (0.64-0.74 x) and IQ2_S (about 1.0); it holds for
IQ2_XXS, IQ2_XS only. Median over the seven types about 1.0. Cause of the miss: I reasoned from the neighbour search
alone; on the 4-weight lattices of IQ3 its lists are short and ggml's plain loop is cheap (measured next).
What follows: "slower than ggufpacker" (written in PRIOR_ART_gguf_recipe.md) was WRONG - that tool calls
llama-quantize, which runs this same search at this same speed; the comparison I made was our i1 repositories
(codebook files) against its bartowski repository (K files). Corrected there.
The first run showed the port 2 x slower with no fused sites (0.55 vs 1.27 MB/s on IQ2_XXS). Measured again with the
masks interleaved (maskspeed, 5 settings x 4 types): 1.33-1.44, 2.53-2.80, 1.00-1.06, 1.00-1.11 MB/s whatever the
mask. It was the laptop (the first run started right after two compilations), not a slow path.
Exactness, same runs: the port equals the reference built WITHOUT contraction on 4096 of 4096 blocks for all seven
types once the reference sorts stably. With mingw's qsort IQ1_M differs in 80 of 4096 blocks: ggml's IQ1 routines
sort with qsort and compare values only, so equal weights may come out in any order; glibc's merge sort keeps them in
index order (what the port does and what the real files show, 32,756 of 32,756). HYPOTHESIS CONFIRMED by the stable
build (ref_stable_qsort.c): 4096 of 4096. Consequence for other platforms: a file quantised on Windows or macOS
(another qsort) may differ from a Linux file in IQ1 blocks with equal weights - not reproducible by any mask, only by
knowing that C library's qsort. Not met on real files so far.
With clang's own contraction (zig -O3 -march=native) and the gcc mask (FZ_GCC + GZ_ALL) every type is equal on 4096 of
4096 except IQ1_S: 4094 - clang fuses one IQ1_S site differently from gcc. Not searched (no real clang-built file in
hand).

### Outcome of the cheap levers (measured 10:45-10:47, 2048 real blocks, one thread; MB/s base -> variant)
a. -O3: IQ2_S 2.34-2.49 -> 2.50, IQ3_S 1.54-1.59 -> 1.68, others inside the run-to-run spread (two base runs differ
   by up to 12 %). Nothing to take. Holds.
b. -O3 with the AVX2 instruction set (x86_64_v3): IQ3_XXS 0.88-0.99 -> 1.06, IQ3_S 1.54-1.59 -> 1.88 (+18 %), the IQ2
   and IQ1 types unchanged. Only IQ3 moves; "most types +5-15 %": FAILED. Bytes: crc equal under every flag set (holds).
c. plain neighbour search on IQ3: 0.87 and 1.43 against 0.88-0.99 and 1.54-1.59 - not faster. FAILED: the coefficient
   form is not what costs IQ3.
Then counted instead of guessing again (cycle counters around the parts of the candidate loop, profiling copy):
| type | k cycles a block | rounding | lattice lookup | neighbour search | compare + sums | outside the loop | candidates repeated | searches a block (cycles each) |
|---|---|---|---|---|---|---|---|---|
| IQ2_XXS | 185 | 2 % | 13 % | 53 % | 8 % | 24 % | 66 % | 350 (278) |
| IQ2_XS | 277 | 4 % | 12 % | 58 % | 8 % | 17 % | 72 % | 388 (415) |
| IQ2_S | 167 | 6 % | 21 % | 33 % | 13 % | 27 % | 68 % | 339 (164) |
| IQ3_XXS | 408 | 2 % | 25 % | 51 % | 12 % | 10 % | 46 % | 1571 (132) |
| IQ3_S | 294 | 2 % | 26 % | 48 % | 12 % | 12 % | 35 % | 824 (171) |
CONSEQUENCE: lanes over the scale candidates (my "2-3 x" lever) can only touch rounding + sums = 10-19 % of the time:
ceiling below 1.25 x. DROPPED without building it (her rule: no small gain for complexity).
The time is the neighbour search (33-58 %), and 35-72 % of the candidates turn out to be repeats of the one before -
found only AFTER their searches ran.

### Lever L2: a certified winner over a range of scales (prediction written 10:49, before building)
For a group's lattice point the search minimises s (s Q_j - 2 P_j) over the neighbours j. When neighbour j* wins alone
by the margin at the current scale AND at the last scale of the candidate loop, it wins at every scale between:
(s Q_j - 2 P_j) - (s Q_j* - 2 P_j*) - 2^-14 S(s) / s is concave in s (S(s) / s is convex), positive at both ends,
hence positive between. So the searches of the later candidates on the same lattice point need no scan.
Prediction: 50-70 % of the searches are answered by the certificate; speed +20-40 % on the IQ2 types, +15-30 % on
IQ3. 55 %. Bytes unchanged (test_ggufq_c: fast against plain on 885,000 blocks; crc of cbxspeed): 90 %.

### Outcome of L2 (measured 10:54): FAILED, reverted (research/intcoder/cbx/apply_l2.py keeps the change)
Bytes unchanged (crc equal on all seven types), speed not better: IQ2_XXS 1.38 -> 1.38-1.39, IQ2_XS 1.07-1.12 ->
1.06-1.12, IQ2_S 2.76-2.97 -> 2.29-2.37, IQ3_XXS 1.06-1.09 -> 0.94-0.95, IQ3_S 1.82-1.85 -> 1.52-1.55 MB/s.
Cause, counted: the certificate does answer 36-53 % of the searches (predicted 50-70 %), but it is OBTAINED in only
18-38 % of the scans that end with one winner - the winner at the current scale is usually not the winner at the far
end of the loop - and each attempt costs about one more scan. Scans saved = scans added.
A cheaper certificate would need the crossing scale of every neighbour (a division each): computed, that saves at
most 20 % of the search time = 10 % of the whole. Not built.

### Rebuild hint, lab (prediction written 10:54, before the measurement; mk_hintlab.py, hintlab.py)
What: the packer stores, for every sub-block, which of the 13-31 scale candidates won; the rebuild evaluates that
one candidate. Same bytes by construction (only the winner writes the levels and the scale).
Hint cost measured first (4096 real blocks, order-0 entropy of the winner): IQ2_XXS 1.84 bits a sub-block = 2.8 % of
the tensor, IQ2_XS 4.11 = 11.1 %, IQ2_S 4.18 = 10.2 %, IQ3_XXS 4.82 = 4.9 %, IQ3_S 4.16 = 3.8 %.
Speed computed from the profile (time outside the loop + loop / candidates): 3.3, 4.7, 3.2, 7.7, 6.0 x.
Prediction for the measurement: 2.5-6 x a type (the part outside the loop is underestimated by the counters), all
blocks equal to the full search. 70 %.
What it decides: a "fast rebuild" profile would put codebook tensors at 3-11 % of themselves instead of 0.01 % and
rebuild them several times faster - a format decision for her, nothing is added to the package.

### Outcome: rebuild hint, lab (measured 10:56, 4096 real blocks, one thread; hintlab.py)
| type | full search MB/s | with the hint MB/s | times | blocks equal to the full search | hint, % of the tensor (order-0 entropy) |
|---|---|---|---|---|---|
| IQ2_XXS | 0.98 | 2.80 | 2.8 | 4096 of 4096 | 2.8 |
| IQ2_XS | 1.07 | 6.38 | 6.0 | 4096 of 4096 | 11.1 |
| IQ2_S | 2.83 | 13.92 | 4.9 | 4096 of 4096 | 10.2 |
| IQ3_XXS | 1.07 | 10.41 | 9.8 | 4096 of 4096 | 4.9 |
| IQ3_S | 1.86 | 9.28 | 5.0 | 4096 of 4096 | 3.8 |
Prediction 2.5-6 x: holds for four types, IQ3_XXS is better (9.8 x; it has 31 candidates). Bytes equal: holds.
NOT in the package: it is a format decision (a codebook tensor would cost 3-11 % of itself instead of 0.01 %, the
rebuild of those tensors would be 3-10 times faster). IQ1 types not tried (another routine). MEASURED in the lab on
blocks; the size and speed of a whole repository with hints are COMPUTED from these, not measured.

### Outcome: the packer no longer re-quantises its samples (mlcodec/gguf_repo.py, "lead"; measured 10:58)
A tensor's first 256 and 2048 blocks were re-quantised for the build question and then again with the whole tensor:
N + 2304 blocks of work for N blocks (more when the first build tried is not the right one). Now N.
Same test inputs (tests/test_gguf_repo.py, research/intcoder/cbx/packcount.py): 24,384 -> 21,056 blocks through the
re-quantiser (-13.6 %), 197 -> 178 calls; all four test scripts pass. On a real tensor the saving is 2304 / (N + 2304):
42 % for a 3,136-block tensor of a 0.5 B model, 4 % for a 53,760-block one. Whole-repository pack speed NOT measured
again (needs the server).

### Outcome: verifier on honest fixtures (measured 10:53-11:00; verifier_fixture.py, verifier_fixture_result.txt)
35 fixtures checked. 29 at 100 % with no block missed. Not at 100 %: mradermacher i1 Q4_K 2 of 32,756 blocks,
Q5_K 3 of 32,756, Q5_1 1 of 262,080; static Q3_K 95.96 %; unsloth IQ4_NL 99.912 %, IQ4_XS 99.869 %.
Prediction "K types with a matrix 97-99.9 %, not 100 %": WRONG in the good direction for Q3_K, Q6_K (mradermacher)
and Q3_K, Q4_K, Q5_K (bartowski): 100 %; right for Q4_K / Q5_K of mradermacher (99.99 %). "All K fixtures >= 99 %":
FAILED on static Q3_K (95.96 % - its plain search has no fused form in the port; known limit, STATUS.md).
Why I was wrong on the matrix K types: I read "0.03-0.06 % of the tensor" as unexplained blocks. What those bytes
are instead was NOT measured (guess: the fixed cost of nearly empty residual streams).
Tamper test, 24 fixtures: the blocks that lose the verdict are exactly the 5 changed ones, every time.
My first run of the script showed Q4_0 / Q4_1 / Q5_0 / Q5_1 at 0-1 %: a defect of the SCRIPT (a partial last row in
the fixture made the row-sigma lookup fail and the exception was swallowed, so only the plain class was scored).
Fixed (whole rows only, failures printed): 100 %.
Evaluation written: VERIFIER_evaluation.md.

### unsloth, third hypothesis: the quantiser used another matrix run (2026-12-03 13:19; imx_meta.py, headers by range requests)
The quant files' headers against the shipped matrix file: quantize.imatrix.file "Qwen3.5-0.8B-GGUF/imatrix_unsloth.gguf",
dataset "unsloth_calibration_Qwen3.5-0.8B.txt", entries 186, chunks 80 - the shipped file says dataset the same, 80
chunks, 186 tensors. NOT supported: the recorded run has the same settings. Not excluded: a rerun with the same
settings on a GPU (sums in another order) would record the same keys and differ by about the measured 1e-5.
Also seen (undiag.py, rerun): in the 1024-column tensors the first 256 columns hold twice the misses of the others
(IQ2_S 52 / 28 / 24 / 19, IQ3_XXS 29 / 9 / 14 / 14); the 3584-column IQ3_S tensor shows no such step.

### unsloth, fourth hypothesis: the misses are near-ties flipped by a ~1e-5 change of the matrix (written 13:20, before unnoise.py runs)
Why 1e-5 is plausible: the matrix is a float32 sum over 80 x 11,264 = 901,120 tokens; summed in another order (GPU
batches, another thread split) such a sum moves by sqrt(n) x 6e-8, about 6e-5 relative - the size the stored scales
need. A rerun, or the sums kept in another precision before saving, would not show in the header keys.
Predictions: (1) one noise level between 3e-6 and 3e-5 on the matrix changes about as many blocks as are observed
missed, for all four types within a factor 3 (IQ2_XXS fewest, IQ2_S most). (2) At that level, 4 noisy runs reproduce
the file's bytes exactly in 30-70 % of the missed blocks. (3) Tampered blocks: 0 of 5 reproduced. (4) Float noise of
the same size changes a similar number of blocks (both are input noise) - so this test alone will NOT tell matrix
from float; it tells "near-tie of a tiny input change" from "something else".
What it changes: if (2) holds, the verifier can call such blocks "explained as a tie" by a stated rule, and the
remaining unexplained share is what is left; if (2) fails, the cause is not a small input change.
OUTCOME (13:22, unnoise.py, 4 seeds a level, 1 s a run): the misses ARE near-ties of a tiny input change.
| type | missed | blocks changed by matrix noise 3e-6 (4 seeds) | file's misses reproduced exactly, matrix 3e-6 / 3e-5 | float 3e-5 | tampered reproduced |
|---|---|---|---|---|---|
| IQ2_XXS | 7 | 6-12 | 5 / 6 | 6 | 0 of 5 |
| IQ3_XXS | 251 | 260-269 | 194 (77 %) / 205 (82 %) | 198 | 0 of 5 |
| IQ3_S | 224 | 37-49 | 37 (17 %) / 60 (27 %) | 186 (83 %) | 0 of 5 |
| IQ2_S | 656 | 671-684 | 488 (74 %) / 504 (77 %) | 495 | 0 of 5 |
(1) HELD, better than predicted: the smallest noise changes nearly exactly as many blocks as unsloth's file differs
in (IQ3_XXS 260-269 against 251, IQ2_S 671-684 against 656), and the count hardly grows with 10x more noise. So these
blocks are TIES in our own arithmetic: any change at all flips them. (2) HELD (71-86 %) except IQ3_S matrix (17-27 %);
IQ3_S needs float-sized noise (83 % at 3e-5) - its misses are mostly the block scale one fp16 step off, which a
random push reproduces half the time, so that figure is weaker evidence. (3) HELD: 0 of 5 everywhere.
(4) HELD: float noise reproduces as many; the test does not tell matrix from float.
Meaning: unsloth's build computes some sum differently from ours in the last bits (not a fused product, the mask
search excluded those); the blocks this decides are those where two candidates are tied. The CAUSE in unsloth's
build is still not found; what the block bytes are is now explained for about 3 in 4 of the misses.

### The few blocks honest fixtures miss: the same near-ties? (written 13:22, before knoise.py runs)
Fixtures: K_Q4_K (2 missed of 32,756), K_Q5_K (3), S_Q5_1 (1 of 262,080), U_IQ4_NL / U_IQ4_XS (unsloth, 0.09-0.13 %),
S_Q3_K (static, 95.96 %: a known gap of the port - its plain search has no fused form).
Predictions: the 6 mradermacher / static Q5_1 blocks: 4-6 reproduced by matrix or float noise of 1e-6..1e-5 (ties);
unsloth IQ4: 60-90 % reproduced, as its codebook types; static Q3_K: under 20 % reproduced (a code gap, not ties).
Tampered blocks: 0 of 20 accepted at any level.
OUTCOME (13:29, knoise.py, 8 seeds a level): every remaining miss of the honest fixtures is a near-tie.
| fixture | missed | reproduced by float noise 1e-6 / 1e-5 / 1e-4 | by matrix noise 1e-6..1e-4 | tampered accepted |
|---|---|---|---|---|
| K_Q4_K mradermacher i1 | 2 of 32,756 | 2 / 1 / 2 | 0 | 0 of 20 |
| K_Q5_K mradermacher i1 | 3 of 32,756 | 3 / 3 / 3 | 0 | 0 of 20 |
| U_IQ4_NL unsloth | 230 of 262,144 | 212 / 219 / 229 | 12-13 | 0 of 20 |
| U_IQ4_XS unsloth | 43 of 32,768 | 40 / 42 / 43 | 2 | 0 of 20 |
| S_Q3_K static | 1,323 of 32,756 | 1,283 / 1,279 / 1,257 | (no matrix) | 0 of 20 |
(S_Q5_1 has 0 misses in this run; the "1 of 262,080" of the earlier table is not reproduced - not looked into.)
Predictions: mradermacher 4-6 of 5 HELD (5 of 5); unsloth IQ4 60-90 % - better, 92-100 %; tampered 0 HELD;
static Q3_K "under 20 % (a code gap, not ties)" FAILED: 97 %. Post-mortem: I took "its plain search has no fused form
in the port" as a cause of a different kind; but a missing fused form changes only last bits, and a last-bit change is
exactly what flips a tie. The noise test shows WHICH blocks are ties, not which arithmetic the uploader's build used.
Rule that follows (for the verifier, not yet in the package): a block is "derived up to a tie" when the quantiser's
output for the official weights changed by at most 1e-6 relative (8 fixed seeds) equals the file's bytes. 1e-6 is
about 1/4000 of a bf16 step, so no other bf16 model produces it; 0 of the 120 tampered blocks passed it.

### unsloth, fifth hypothesis: the matrix was used with another constant factor (written 13:58, before unscale.py runs)
Evidence that points here (census pass 2, census_results_tie): in unsloth's files every tensor quantised WITHOUT the
matrix is 100 % exact (Q3_K..Q6_K, 31 tensors), every tensor WITH it misses 2-8 % - so the float and the build are
right and only the matrix path differs. The shipped file: in_sum2 and counts, one count a tensor, 907,601 everywhere
(not 80 x 11,264 = 901,120). A constant factor on the whole matrix does not change which candidate wins in exact
arithmetic (every comparison scales alike) but changes the last bits - which flips exactly the ties we found.
Test: re-quantise the fixtures with the matrix = in_sum2 x k for k in {1/907601 (ours), 1/901120, 1/80, 1/11264, 1,
1/907601 in double, (1/907601) as a float32 multiplier}. Prediction: one of them brings IQ2_S from 656 misses to under
50 and IQ3_XXS from 251 to under 20; if none does, the factor is not the cause. 35 %.
OUTCOME (14:00, unscale.py): FAILED. Missed blocks with each form of the matrix (best build each):
IQ2_S ours 656 | /901120 700 | /80 687 | /11264 706 | no division 701 | double 656 | x float32(1/count) 657 | /(count/80)/80 656;
IQ3_XXS 250 | 270 | 233 | 254 | 264 | 250 | 238 | 239; IQ3_S 222 | 220 | 221 | 227 | 231 | 222 | 225 | 223; IQ2_XXS 7 | 8 | 7 | 9 | 10 | 7 | 7 | 5.
Every factor flips about as many ties as ours and none matches the file: the factor is not the cause.
Where the unsloth question stands now (measured, census pass 2 + fixtures):
- the float and the build are right: every tensor quantised without the matrix is exact (31 of 31 in the census);
- the misses are ties of the matrix-weighted path: a per-column change of the matrix by 3e-6 reproduces 74-82 % of
  them in IQ2_S / IQ3_XXS; float noise of 1e-6 reproduces most in IQ4_NL / IQ4_XS;
- rejected: legacy-format matrix values, summation order of the refit, another matrix run recorded in the header,
  a constant factor on the matrix.
- open: which last-bit difference in unsloth's matrix path decides the ties. The shipped count is 907,601 tokens,
  not 80 x 11,264 = 901,120; not followed further.

## The rebuild hint in the package, on whole repositories (written 14:01, before hint_job.py runs)
Package code 9a3337b: pack(hints=True) / --hints; off by default (the default is Sofi's decision). Measured so far on
real blocks only (hintcheck.py, 8 laptop threads, 32,768 blocks a type, bytes equal to the full search in all five):
IQ2_XXS 4.0x (hint 3.2 % of the tensor), IQ2_XS 5.6x (11.3 %), IQ2_S 8.3x (10.3 %), IQ3_XXS 7.8x (5.0 %), IQ3_S 7.4x (8.0 %).
Runner job: the same repository packed and rebuilt with and without hints (upstream weights and matrix named).
Predictions for case 5 (mradermacher Qwen2.5-Coder-0.5B i1, 24 files, 8.57 GB; before: 0.04 % of raw, rebuild 48 MB/s):
container 1-3 % of raw with hints; rebuild 90-150 MB/s (2-3x: the IQ2 / IQ3 tensors take most of the rebuild time,
the hint cuts them 4-8x); pack 10-30 % slower; 24 of 24 byte-identical both ways. Cases 6 / 7 (1.5-1.7 B) alike in
ratio. Smallest case (14, bartowski SmolLM2-360M) runs first alone as the plumbing check.
Plumbing run (47101567730, case 14, bartowski SmolLM2-360M, 23 files, 6.48 GB, 4 server cores): IQ2 / IQ3 tensors are
only 1 % of this repository. Without hints 0.039 % of raw, pack 29.2 MB/s, rebuild 72.3 MB/s; with hints 0.066 %,
pack 28.3, rebuild 78.7 MB/s (+9 %); hints 2.8 % of those tensors; 23 of 23 byte-identical both ways.
Five cases started 14:16: 5, 6, 7 (mradermacher i1), 12 (unsloth), 13 (bartowski 0.5B).
Partial OUTCOME (14:41, run 47103990366, cases 5 and 13 of 5; 4 server cores; every file byte-identical both ways):
| case | IQ2/IQ3 share of the bytes | container without -> with hints | rebuild MB/s without -> with | pack MB/s |
|---|---|---|---|---|
| 5 mradermacher Coder-0.5B i1, 8.57 GB | 3 % | 0.043 -> 0.194 % | 47.4 -> 52.8 | 22.5 -> 18.7 |
| 13 bartowski Qwen2.5-0.5B, 9.85 GB | 1 % | 0.036 -> 0.103 % | 62.7 -> 51.7 | 29.8 -> 26.3 |
| 14 bartowski SmolLM2-360M, 6.48 GB | 1 % | 0.039 -> 0.066 % | 72.3 -> 78.7 | 29.2 -> 28.3 |
Prediction "rebuild 2-3x faster, container 1-3 %": FAILED both ways. Cause, measured in these lines: the IQ2/IQ3 tensors
are 1-3 % of these repositories' bytes, not the 20-25 % I assumed without listing the types (the listing lesson again).
At 3-10 MB/s those tensors were a minority of the rebuild time; the hint removes part of it (case 5: -19 s of 181).
Case 13 rebuilt SLOWER with hints (157 -> 190 s): not explained by the hint (its tensors are 0.12 GB); runner noise
suspected, not measured (one rebuild a setting). Recommendation: the option stays off by default; it pays only for
repositories made mostly of IQ2/IQ3 files.

## Builds by other compilers (written 14:43, run 47108307913 started 14:44, before any result)
llama.cpp v1.1.0 built on four GitHub runners (ubuntu gcc, macos-14 Apple clang arm64, macos-13 Apple clang x86_64,
windows MSVC), default CMake Release flags; bartowski's Qwen2.5-0.5B-Instruct f16 quantised to Q4_K_M, Q6_K, IQ4_XS,
IQ3_XXS, IQ2_XS, IQ1_S with his matrix and to Q4_K_M, Q3_K_M, IQ4_XS without; builds_job.py checks up to 4 tensors a
type against the f16 and searches the fused sites where the known masks reach under 99.9 %.
Predictions: (1) ubuntu gcc, the control: every type >= 99.9 % with the known masks (else the job is wrong).
(2) MSVC: does not contract by default -> the no-fusion mask, >= 99.9 % for every type except IQ1_S (another qsort
tie order): 65 %. (3) Apple clang (both): contracts within a statement by default -> known masks under 99 % for the
K types, and the greedy search finds a mask >= 99.9 %: 50 %; arm64 and x86_64 the same mask: 60 %.
(4) IQ1_S: not 100 % on macOS and Windows (tie order of their qsort), 100 % on gcc: 70 %.

## Benchmark repository Qwen/Qwen2.5-1.5B-Instruct-GGUF: its fp16 file against the published weights (14:49; qrev.py, run 47109056792)
Revisions: the Instruct repository has had ONE safetensors file since 2024-09-25 (lfs dd924a11); no other revision to try.
Its fp16 GGUF against it, 2^16 values from the middle of six tensors: token_embd equal 100 %; blk.27.attn_output 98.2 %
equal; blk.0.ffn_down, blk.10.attn_q, blk.20.ffn_gate 0 % equal, correlation 0.989-0.993, |gguf|/|upstream| median
0.52-0.74; blk.5.attn_norm x 1.84 (correlation 0.72). Against the base model: no better. So not another checkpoint:
norms scaled UP and the matrices after them scaled DOWN - an equivalent model with per-channel scales moved (as AWQ's
scale search does before export). Prediction for qrev2.py (written now, before it runs): in attn_q / ffn_gate /
ffn_down the ratio gguf / upstream is one number per INPUT column (spread across rows under 1e-3 relative in 90 % of
columns), and fp16(upstream x c_col) with c_col a float32 reproduces 60-95 % of the values exactly.
If so: such a tensor costs a scale vector plus a sparse residual instead of the 15.9 % this repository is at now.
OUTCOME qrev2 (14:51, run 47109407287; 64 whole rows a tensor): HELD. Ratio gguf / upstream is one number a
column: row-to-row spread 1.6e-4, under 1e-3 in 100 % of the columns of attn_q, attn_k, attn_v, ffn_gate, ffn_down;
fp16(upstream x median ratio of the column) gives the file's value in 94.4-96.0 % of them. The same vector (range
0.45..2.22) scales attn_q, k, v and is the inverse of attn_norm's change (norm: 92.8 % exact with it); attn_output and
output (= token_embd) are unchanged (98.4 %, 100 %). ffn_up fits neither a column nor a row scale (0.5 %, 1.0 %):
expected two-sided (its input columns from ffn_norm, its rows from ffn_down's scale). Next: qrev3 - the two-sided fit
for ffn_up and a per-column search of the float32 factor (multiply or divide) for the last 4-6 %.
OUTCOME qrev3 (14:55, run 47109779003; 256 whole rows a tensor): with the best float32 factor of each column
(neighbours of the median, multiply or divide) the fp16 values come back exactly in 98.1 % (attn_q), 96.7 % (ffn_down),
97.2 % (ffn_gate); multiply chosen in 94-97 % of the columns. ffn_up is two-sided: a row scale and a column scale fit
it to 2.1e-4 (log residual under 1e-3 for 98.7 % of the values), 72.9 % exact with the fitted scales unrefined.
So Qwen's own fp16 GGUF IS the published weights with per-channel scales moved - not another checkpoint; the
benchmark's "no matching float" for this repository was wrong. Coding it: a scale vector a tensor (one or two) plus a
residual of 2-4 % of the values. Not built yet.

## Column-scaled float references in the package (written 14:58, before the benchmark run)
Code (gguf_repo._pair_scaled, segment keys cs / cc): a float tensor that pairs with no upstream tensor bit for bit is
tried as upstream x one float32 factor a column (median ratio on up to 256 rows, then the best of +-8 float32
neighbours per column); used when at least half the sampled values come back exactly. Test: a 64 x 1024 tensor with
random factors in 0.45..2.2 costs 10.6 KB instead of 225 KB, byte-identical. ffn_up (two-sided) is NOT covered.
Prediction for the benchmark repository Qwen/Qwen2.5-1.5B-Instruct-GGUF (stref job 6, upstream named; now 15.87 %):
5-9 %. Reasoning: ffn_up is about a quarter of the fp16 file's bytes and stays coded alone; the other matrices drop
to the 2-4 % of values that differ plus scales; the quant files were already predicted from the fp16 seat.
Byte-identical rebuild: certain, or the code is wrong.
OUTCOME, compiler builds (15:24; run 47110334606; raw lines in builds_results/run47110334606.txt). llama.cpp
v1.1.0, bartowski Qwen2.5-0.5B f16 and matrix; up to 4 tensors a type, 494-16,352 blocks a line.
- macos-14: no runner was assigned in two runs (cancelled); macos-13 (the only x86_64 Apple image) no longer served.
  So Apple clang was measured on arm64 only (macos-15); Apple clang x86_64 NOT measured.
| build | with the masks the package knows | after the greedy search |
|---|---|---|
| MSVC 14.52 (windows-latest, x86_64) | 100 % in every type and file (no fusion, fz 0) | - |
| Apple clang (macos-15, arm64) | IQ types 100 %; Q4_K 97.6-99.3 %, Q2_K 98.2 %, Q6_K 99.1-99.3 %, Q5_1 99.85 %, IQ3_XXS 99.90 % | 100 % (Q4_K fz 1b800a804 / 8804, Q2_K 1806a844, Q5_1 a804, IQ3_XXS gz a), Q6_K 99.949 % (fz 60000000000000: 1 of 1,976 blocks left) |
| gcc (ubuntu-latest, x86_64; the CONTROL) | IQ types 100 % but IQ4_XS without matrix 99.949 %; Q4_K 97.8-98.6 %, Q2_K 98.3 %, Q5_1 99.74 %, Q5_K 99.80-99.93 %, Q5_0 99.92-99.97 % | 100 % (Q4_K fz 8880 / 1e000ae00, Q2_K 2af44, Q5_1 28e00, Q5_K 80); Q5_0 / Q6_K / IQ4_XS left at 99.92-99.97 % (not searched: over the 99.9 % line) |
Predictions: (1) gcc control >= 99.9 % with known masks: FAILED - a 2026 gcc build on today's runner CPU fuses other
sites than the 2024 builds the masks came from; the masks belong to a build (version + flags + CPU), not to "gcc".
(2) MSVC no fusion, all >= 99.9 %: HELD (100 %). (3) Apple clang: known masks under 99 % for K types (97.6-99.3 %) and
the search reaching >= 99.9 %: HELD except Q6_K's last block. (4) IQ1_S not 100 % on macOS / Windows: FAILED - 100 %
on all three (1,976 blocks each); the tie-order difference seen on another Windows build did not show here.
Not done: one mask per BUILD (the search ran per type; the union of a build's per-type masks has not been checked
across all types), and adding the new masks to the packer's list.
OUTCOME, Qwen benchmark repository with column scales (15:29; run 47111685991, code 2d0e…; stref job 6): HELD.
13.32 GB, 9 files; upstream paired 255 of 339 tensors (115 before); the fp16 file 84.51 % -> 20.57 % of itself; the
repository 15.87 % -> **5.53 %** of raw (predicted 5-9 %); rebuild EXACT (9 of 9 files, sha256), 53 MB/s; pack 20 MB/s.
Left unpaired: the 28 ffn_up matrices (two-sided scales) and 56 norm vectors. Benchmark total, COMPUTED from this line
and the 19.53 % table: about 18.3 % (19.53 % before). Next: two-sided scales (row x column) for ffn_up - prediction
(written now): the repository 5.53 % -> 2-3.5 %, the fp16 file 20.6 % -> 5-10 %.

## ccore and HauhauCS: what reference is reachable? (written 15:34, before lowrank.py runs)
ccore/Qwen3.5-4B-3D-Coder holds its OWN safetensors (4 files, 9.1 GB) next to its Q4_K_M and Q8_0; the benchmark took
the card's base (Qwen3.5-4B) as reference, never these. HauhauCS: no unquantised Gemma-4-12B QAT weights are public; the
nearest public file of the QAT model is google/gemma-4-12B-it-qat-q4_0-gguf (QAT weights sit near the Q4_0 grid).
Predictions: (1) ccore's Q8_0 matches its own safetensors bit for bit in >= 99 % of blocks (the safetensors ARE the
fine-tune): 75 %. (2) HauhauCS Q4_K_M minus google's Q4_0 (dequantised), per matrix: one singular value stands out
of the quantisation noise in the matrices that write to the residual stream (attn_output, ffn_down) - abliteration is
rank one there: 60 %. (3) ccore minus base Qwen3.5-4B: full rank (an ordinary fine-tune, not a merged LoRA): 70 %.
OUTCOME lowrank.py (15:41, run 47117191223):
(1) ccore Q8_0 against its OWN safetensors: 79.2-80.2 % of blocks exact (plain reading only, no fp16 reading tried);
against the base Qwen3.5-4B: 0 %. So the safetensors in the repository ARE the fine-tune; the benchmark never used them
(its upstream search skips the repository itself). ">= 99 %" not reached in this check - the remaining 20 % NOT
measured (the fp16 reading is the first suspect). (3) "ccore minus base is full rank": moot - the right reference exists.
(2) HauhauCS minus google's QAT Q4_0 (dequantised): |diff| / |w| 6.3-8.7 % (the Q4_K-vs-Q4_0 noise); in layer 10 no
singular value stands out (top one 0.7-1.3 % of the energy); in layer 30 ffn_down one does (21 %). PARTLY: an edit of
rank one is visible in some layers only, under quantisation noise everywhere. No cheap route found for HauhauCS beyond
the measured 7-21 % with a file of another repository; not pursued further.
Next: ccore with its own safetensors named (stref_self.py, job 8). Prediction: 55.72 % -> 0.1-2 % (the Q4_K_M and Q8_0
derived from them; the mmproj file stays as it is).

## Ternary-Bonsai: PTQ1_0 against Q2_0 with ggml's scaled base-3 layout (written 15:52, before tern.py runs)
Library extended (24 bytes x 5 trits + 2 x 4, the scale first or last, digit-major or byte-major; the 2-bit file
sequential or in planes), on the same 2,048 x 64 weights of six tensors. Prediction: one layout pair gives >= 99 %
agreement under one symbol mapping in at least 4 of 6 tensors: 40 %. If yes, the PTQ1_0 file (2.0 GB) becomes a link
to the Q2_0 file's symbols plus its scales.
OUTCOME tern.py (15:54, run 47120452116): FAILED. Best agreement 0.498-0.504 in all six tensors (output,
token_embd, attn_gate, attn_qkv, ffn_down, ffn_gate), the same layout pair winning everywhere - the level a guess
reaches when about half the symbols are zero. My candidate layouts are not the fork's. Next: read the fork's source
(block structs, dequantize functions) instead of guessing.
OUTCOMES (16:00):
- Qwen with two-sided scales (run 47116844072): paired 283 of 339 tensors; fp16 file 84.51 -> 5.72 % of itself;
  repository 15.87 -> **1.57 %** (predicted 2-3.5 %: better than the range); rebuild EXACT 9 of 9, 55 MB/s.
- ccore with its own safetensors named (run 47118477060): 62.22 % alone -> **8.98 %** (benchmark figure with the
  card's base: 55.72 %); Q8_0 95.90 -> 11.52 % of itself, Q4_K_M 5.59 -> 6.89 % (WORSE than with the repository's own
  Q8_0 as its seat); rebuild EXACT 3 of 3. Prediction 0.1-2 %: FAILED. Measured cause so far: only 80 % of the Q8_0
  blocks derive from these safetensors in the plain reading; the other 20 % NOT yet explained.
- Ternary fork source (PrismML-Eng/llama.cpp, branch prism, commit 9470eb93): Q2_0 (id 42, also in mainline) and
  PQ2_0 (142): fp16 d first, 2-bit codes LSB first, value (q-1) d, d = absmax of the group (64 / 128); PTQ1_0 (143):
  24 bytes of 5 trits in stages of 16 and 8 bytes (value n*16+m, then 80+n*8+m), 2 bytes of 4 trits, fp16 d LAST;
  trit = ((byte*3^n mod 256)*3)>>8. My guessed layouts had d first and one stage: that is why they failed.
Prediction for tern2.py (written now): with the true layouts, PQ2_0 and PTQ1_0 hold the same codes (0..2) and the
same d in >= 99.9 % of 128-groups; Q2_0's codes equal PQ2_0's in >= 99 % of weights (its d is the absmax of 64
instead of 128): 70 %.
OUTCOME tern2.py (16:04, run 47122186931): HELD, fully. 202 tensors in all three files; on 12 of them (2,048
groups of 128 each): PTQ1_0 codes = PQ2_0 codes 100.000 %, d equal 100 %; Q2_0 codes = PQ2_0 codes 100.000 %, PQ2_0's d
= the larger of the two Q2_0 d 100 %; code 3 never used. The three files are one ternary model in three packings.

## Ternary packings in the package (written 16:12, before the benchmark run)
Code: gguf_parse knows ids 42 / 142 / 143 (Q2_0, PQ2_0, PTQ1_0); gguf_repo._tern_decode / _tern_encode (the fork's
packing); a tensor of one of these types whose seat (the same tensor in another file) is of another of them is stored
as the repacked seat XOR the file (segment kind "tc"). The validator now refuses unknown segment kinds. Test: two of
three files repacked, 7.2 KB against 16.1 KB with zstd, byte-identical, a repacked file alone rebuilt with its source.
Prediction for prism-ml/Ternary-Bonsai-2-9B-gguf (stref job 1; now 61.47 %): 25-35 % - the PQ2_0 and PTQ1_0 files
(4.4 GB) become nearly free, the Q2_0 seat and the two Q8_0 files stay as they are. Rebuild byte-identical.
OUTCOMES (16:26):
- Ternary-Bonsai with the ternary packings (run 47124047458): 61.47 -> **33.91 %** (predicted 25-35 %: HELD); rebuild
  EXACT 7 of 7, 105 MB/s. Left: the Q2_0 seat stored at 82.3 % of itself, the DFlash2 Q8_0 (a separate draft model)
  98.7 %, the MTP-Q8_0 file 17.3 %.
- ccore's last 20 % (ccdiag.py, ccdiag2.py): the scale d is right in every block; the codes come back 100 % with the
  quantiser's own unrounded scale (cq) - the Q8_0 IS an exact derivation of the repository's own F16 safetensors.
  What keeps ccore at 8.98 %: 203 of 724 tensors find no upstream tensor of the same element count - the converter
  concatenates q / k / v (and Qwen3.5's linear-attention projections) into one tensor. Pairing a tensor with a
  concatenation of upstream tensors is NOT built; it would help the whole Qwen3.5 family (also in the census).
- 13-repository total, COMPUTED from the per-repository lines of run 47013873546 plus today's three runs: 125.3 GB of
  GGUF files; 17.09 % before -> 12.76 % (Qwen + Ternary) -> **9.82 %** when ccore may name its own safetensors.
  (STATUS.md's "109 GB, 19.53 %" does not reproduce from those lines; the difference is NOT reconciled.)
  Largest left: HauhauCS 6.16 GB, Ternary 4.33 GB, ccore 0.71 GB.

### Totals reconciled (16:29; stref_results3/SUMMARY.txt and today's three runs)
STATUS's "109 GB / 19.53 %" is the 11-repository set: SUMMARY.txt's 13 rows minus bartowski Qwen2.5-0.5B (9.85 GB) and
bartowski SmolLM2-360M (6.48 GB), which were added later and have no Xet figure (125.32 - 16.33 = 108.99 GB).
| set | raw GB | run 3 | + column scales (Qwen) | + two-sided (Qwen) | + ternary repacking | + ccore naming its own safetensors |
|---|---|---|---|---|---|---|
| 11 repositories (STATUS) | 108.99 | 19.53 % | 18.27 % | 17.78 % | **14.55 %** | 11.18 % (not comparable) |
| 13 repositories | 125.32 | 17.09 % | 15.99 % | 15.57 % | **12.76 %** | 9.82 % (not comparable) |
Per repository (raw GB, % of raw): Qwen2.5-1.5B 13.32 GB 15.87 -> 5.53 -> 1.57; Ternary-Bonsai 12.77 GB 61.47 -> 33.91;
ccore 7.87 GB 55.72 -> 8.98 with its own safetensors named. The other ten unchanged (SUMMARY.txt).
ccore's figure compares unequal things: its reference (its own safetensors, 9.08 GB) is in the same repository but is
counted neither in the raw (the 3 GGUF files, 7.87 GB) nor in the stored bytes - for the other repositories the named
reference lives in ANOTHER repository. Honest headline: 14.55 % (11) / 12.76 % (13). Counting ccore fairly would need
its safetensors packed in the same container (raw 16.95 GB) - not measured.

### Rebuild hint, the last two cases (run 47103990366, cases 6 and 7; every file byte-identical)
| case | IQ2/IQ3 share | container without -> with | rebuild MB/s | pack MB/s |
|---|---|---|---|---|
| 6 mradermacher Coder-1.5B i1, 19.27 GB | 19 % | 0.041 -> 0.886 % | 15.9 -> 24.1 (1.52x) | 8.6 -> 7.2 |
| 7 mradermacher SmolLM2-1.7B i1, 20.12 GB | 22 % | 0.032 -> 1.023 % | 9.5 -> 14.6 (1.54x) | 5.2 -> 4.3 |
| 12 unsloth Qwen3.5-0.8B, 13.26 GB | 4 % | 0.148 -> 0.344 % | 50.2 -> 65.6 (1.31x) | 19.4 -> 17.0 |
Prediction "rebuild 2-3x, container 1-3 %": container HELD where IQ2/IQ3 are a fifth of the bytes; speed FAILED (1.5x).
Decided (Sofi via the main session, 2026-12-03): off by default.

### ccore: what the 706 MB left are (ccpack.py, run 47140059793)
Every Q8_0 tensor has an upstream tensor of the same element count (concat_probe.py: 0 of 249 without one) - my
"concatenated q/k/v" explanation was WRONG. Measured instead: 690 of the 706 MB are two tensors of the linear-attention
layers: blk.N.ssm_out (Q8_0, stored whole, 256.6 MB: pairs with nothing) and blk.N.attn_qkv (paired, codes predicted
badly: Q8_0 256.3 MB, Q4_K_M 176.4 MB). Hypothesis: the converter reorders the V heads - the rows of qkv's V part and
the columns of ssm_out. Next: vhead_probe.py.
