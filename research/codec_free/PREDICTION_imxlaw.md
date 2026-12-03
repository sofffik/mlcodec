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
