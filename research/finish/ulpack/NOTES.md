# ULPack, our reimplementation from the paper: notes

Paper: A. S. Ashok (University of Waterloo), *ULPack: Reference-Conditioned Lossless Compression of Checkpoint
Trajectories*, arXiv:2610.14184. v1 9 Oct 2026, v2 27 Nov 2026. No public code.

What was read, 2026-12-03: the complete v2 text (arXiv HTML, all sections and Appendices A-G, tables included) and the
text of the v2 PDF (19 pages) searched for implementation parameters; of v1 the passages on the method, Table 2 and
timing. Figures were not looked at (images). Nothing below comes from any other source.

Files here: `ulp.c` (coder), `ulp.py` (build + numpy wrapper), `test_ulp.py` (tests), this file.
Label for any number produced with it: **our reimplementation of ULPack**. It does not read or write ULPack's own
blobs: the paper names the fields of a blob, not their bytes.

The paper's statements are given in my words with the exact place, so each can be looked up; one sentence is quoted
(item 19), because its wording decides a choice.

## How to call it (one thing to get right)

The coder's context is the exponent **field** of the reference value. bfloat16 has 8 exponent bits, IEEE float16 has 5,
and both arrive as uint16. So the caller must say which one it is:

| data in the paper | call |
|---|---|
| BLOOM, Amber, OLMoE, OLMo-2 RLVR (bfloat16) | `ulp.encode(x, y, "bfloat16")` or C `ulp_encode(16, ...)` |
| Pythia, GPT-2 small (float16) | `ulp.encode(x, y, "float16")` or C `ulp_encode_ex(ULP_F16, 0, ...)` |
| OLMo, MultiBERTs (float32) | `ulp.encode(x, y, "float32")` or C `ulp_encode(32, ...)` |

`ulp_encode(16, ...)` means bfloat16. Calling it on float16 data still round-trips, but the context is then 5 exponent
bits plus 3 fraction bits, which is not the paper's model. `ulp_decode(W, ...)` reads the format from the blob.

## (a) What the paper specifies

| # | What the paper says | Where | In `ulp.c` |
|---|---|---|---|
| 1 | Each tensor of checkpoint t is coded against the same tensor of checkpoint t-1 | Sec. 3, first paragraph | one call = one tensor pair |
| 2 | Order-preserving key: sign bit clear -> `u XOR 2^(w-1)`; sign bit set -> `NOT u` | Sec. 3.1; App. A, first equation (and its inverse) | `key`, `unkey` |
| 3 | Displacement = key(target) - key(reference) modulo 2^w, read as a w-bit two's-complement number; large moves wrap around | Sec. 3.1 equation; App. A, paragraph on modular displacement | `(key(x) - key(r)) & mask` |
| 4 | ZigZag: `2d` for d >= 0, `-2d - 1` for d < 0, so -1 and +1 become 1 and 2 | App. A; Algorithm 1 | `zig`, `unzig` |
| 5 | b = bit length of z (0 for z = 0); the leading one is not coded | App. B, first equation | `bitlen32` |
| 6 | Alphabet of b: 17, 17 and 33 symbols for float16, bfloat16, float32 | App. B, paragraph on symbols and contexts | `NB = W + 1` |
| 7 | b is coded in context e, the exponent field of the reference value | Sec. 3.2, model `P(b | e_r)`; App. B table | section 1 |
| 8 | q1 = bit b-2 of z, context (e, b), present only for b >= 2 | Sec. 3.2 `P(q1 | e_r, b)`; App. B table | section 2 |
| 9 | q2 = bit b-3 of z, context (e, b, q1), present only for b >= 3 | Sec. 3.2 `P(q2 | e_r, b, q1)`; App. B table | section 3 |
| 10 | The other max(0, b-3) low bits are written raw, in element order | App. B table; Algorithm 2, line 11 | raw tail |
| 11 | Tables are counted on the tensor itself; the coder is static | Sec. 3.2, last paragraph; App. B, entropy tables | `normalise` |
| 12 | The coder is static-table interleaved rANS (Duda 2013 is the reference) | App. B, entropy tables | `put`, decode steps |
| 13 | Only contexts that occur are sent: their identifiers and their normalised frequency rows | App. B, entropy tables | tables of the 3 sections |
| 14 | b, q1 and q2 are three separate coded stages, followed by the packed tail | Algorithm 2, lines 8-12 | sections 1, 2, 3, tail |
| 15 | Fixed header fields: magic, version, count, lane size, section sizes | App. B, stream layout | 48-byte header |
| 16 | Each stage holds its context ids, frequencies, rANS words and the final state of every lane | App. B, stream layout | same content per section |
| 17 | The header holds the exact number of tail bits (so padding of the last byte is known) | App. B, stream layout | header offset 40 |
| 18 | Decoding: first all b, then both refinements, then the tail, the leading ones and the inverse transform | App. B, text after Algorithm 2 | `dec_impl`, same order |
| 19 | **v2 only.** Within each reference-exponent context ULPack "shifts out low-order zero bits shared by every displacement"; the shift is recorded in the header | App. B, shared trailing zeros | `sh[e]`, shift section |
| 20 | When no shift applies the bytes equal those of the format without the feature | same paragraph | flag bit clear, no section |
| 21 | A blob holds one tensor and is self-contained; grouping tensors into batches does not change any byte | App. B, stream layout and batching | one blob per call |
| 22 | Every bit pattern round-trips (signed zeros, subnormals, infinities, NaN payloads); integers only | App. A, losslessness and edge cases | tests 1-2 |
| 23 | No block size exists: one set of tables per tensor | follows from 11 and 21 | whole tensor = one blob |

Order of operations for the shift (item 19): the GPU paragraph of App. B lists the kernels in the order residual,
exponent and trailing-zero extraction, then the shift, then the ZigZag fold, then the bit length. So the shift is
applied to the signed displacement before ZigZag. `ulp.c` computes `zigzag(d) >> s`, which is the same number when the
low s bits of d are zero.

## (b) What the paper leaves open, and what was chosen

The paper gives **no value** for any of the following. Each choice is mine; none can be checked against the paper
except through the final sizes.

| # | Open point | Chosen | Why; measured effect |
|---|---|---|---|
| 1 | Bits of a normalised frequency | 12 | Common for static rANS and equal to this project's `fdl4`. Measured on 9 synthetic pairs (2^22 values): 10 or 14 bits change the blob by -0.002 .. +0.049 % (14 bits is not smaller with this state width) |
| 2 | rANS state and word width | state in [2^15, 2^31), 16-bit words | Standard; one word at most per symbol. Measured: coded words are 0.02-0.07 % above the ideal cost of the three conditional models (0.11 % worst, in the no-exponent option) |
| 3 | Number of lanes, and what the header field `lane size` is | 8 lanes; symbol j of a section goes to lane j mod 8; one shared word stream per section; the header stores the number 8 | The paper only names the header field, says that final lane states are stored, and that the GPU encoder runs one thread per lane. It may use many more lanes, a fixed number of symbols per lane, or one word stream per lane. Size effect here: 4 bytes per lane and section (96 bytes per tensor) |
| 4 | Lane of a q1 / q2 symbol | index among the elements that have that symbol | not stated |
| 5 | Rule that turns counts into frequencies | nearest whole number, at least 1, remainder to/from the largest; ties to the lowest symbol | not stated; whole numbers only, so every machine gets the same tables |
| 6 | How a table row is stored | length: 16-bit context id + (w+1) 16-bit frequencies; q1/q2: 16-bit context id + one 16-bit frequency (bit 0; bit 1 is the rest) | not stated. Tables + header are 0.10-0.59 % of the blob at 2^20 values; the paper reports 0.01-0.21 % on much larger tensors and 38 kB next to about 296 MB of coded data for one BLOOM delta (about 3.2 kB per tensor if that delta is the 12-tensor unit, which is my inference) - same order, cannot be matched exactly |
| 7 | Header layout and widths | 48 bytes, 64-bit count and sizes (see top of `ulp.c`) | not stated |
| 8 | Bit order of the raw tail | from the least significant bit of each byte upwards | not stated |
| 9 | Shift rule details | shift of context e = number of trailing zero bits of the OR of all displacements of that context (0 if all are zero); also for a context with a single element; stored as a short list after the header only when some shift is non-zero | Literal reading of item 19. On native synthetic data it fires in 6 of 18 tensors, in one to four sparse contexts, and changes the blob by -4 .. +13 bytes. Whether ULPack applies a threshold is not stated |
| 10 | Exponent field per format | bfloat16 bits 14..7, float16 bits 14..10, float32 bits 30..23; zeros/subnormals are e = 0, inf/NaN the largest e, no special case | the paper says exponent field and nothing more; the sign is not part of the context |
| 11 | Empty or tiny sections | a section with no symbols is 2 bytes; fewer than 8 symbols -> that many lane states | not stated |
| 12 | Damaged input | no checksum. The decoder checks every length, table and context, that all rANS words are consumed and all lanes end in the start state, and that the tail-bit count matches; damage inside the raw tail cannot be detected | not stated |
| 13 | Encoder passes | counts; then three reverse rANS passes that recompute the symbols; then the tail. Scratch: 1 byte per value. Coded words are first written at the end of the output buffer, then moved | implementation only, no effect on bytes |

Speed: the paper's stage order is kept (all lengths, then q1, then q2, then tail), each stage a separate pass with 8
interleaved lanes and table lookups; no divisions in the decoder, reciprocal multiplication in the encoder. A single
fused pass per element would likely be faster, but the paper describes separate stages, so it was not done. No SIMD,
no threads.

## (c) Not implemented

- **The first checkpoint and tensors without a reference.** The paper says only that the first checkpoint is stored
  independently (Sec. 3) and that this anchor is left out of its ratios (C.2). It does not say how it is stored. The
  caller must handle them.
- Tensors whose shape or type differs from the reference: not discussed in the paper, not handled.
- Checkpoint container, tensor names, the content-addressed blob store and the 64 MiB batching (App. B).
- The GPU implementation and the NumPy implementation (App. B).
- Alternatives the paper tried and rejected (App. G): previous residual as context; bidirectional / momentum
  prediction; refinement levels 3-6; magnitude-space (sign + magnitude) handling of zero crossings.
- The ablation that feeds byte-grouped residuals to zstd-19.
- Other types (float64, float8, integers). Threads.

Implemented as encoder options because the paper reports numbers for them: `ULP_NO_EXP` (no exponent context, Table
13, column without e_r) and `ULP_NO_SHIFT` (v1 behaviour; Table 10, the Pythia-1B row without the shift).

## (d) The paper's own numbers

**The six ratios** (compressed / raw). They are Table 2 of **v1**. In v2, Table 2 holds different rows (means per
sequence, e.g. BLOOM-176B 0.5134 over 19 pairs, Amber-7B 0.4672 over 3 complete models, Pythia 70M-12B 0.6444); the
six numbers are still in v2, elsewhere:

| Row | ULPack | FM-Delta | ZipNN | XOR+zstd-19 | where in v2 | unit |
|---|---|---|---|---|---|---|
| BLOOM 10k | 0.5705 | 0.6130 | 0.6197 | 0.6209 | Table 6; Table 15 per pair | shard 36, 8 pairs 10k->20k .. 80k->90k |
| BLOOM 5k | 0.5267 | 0.5679 | 0.5880 | 0.5912 | Sec. 5.3; Table 15 per pair | 8 pairs 15k->20k .. 85k->90k |
| BLOOM 1k | 0.3255 | 0.3677 | 0.4483 | 0.4134 | Table 16 | 90k->91k, 91k->92k, 92k->93k (0.3294, 0.3255, 0.3216) |
| Amber | 0.4167 | 0.4660 | 0.5152 | 0.5053 | Table 13, Amber shard row | `pytorch_model-00002-of-00002.bin`, ckpt_100 -> ckpt_101, 3.50 GB |
| Pythia-70m | 0.6012 | 0.6412 | 0.6791 | 0.6861 | Table 10 | 100k -> 101k, complete model, float16 |
| MultiBERTs | 0.7920 | 0.8116 | 0.8099 | 0.8172 | Table 2 | 80k -> 100k, complete model, float32, 534.3 MB; seed not stated |

BLOOM unit (C.1): `bigscience/bloom-intermediate`, file `pytorch_model_00036-of-00072.bin`, the 12 bfloat16 tensors of
transformer blocks 34 and 35, every row, 4.93 GB.

**More numbers that test fidelity** (same data, no extra download):
- Without the exponent context (Table 13; option `ULP_NO_EXP`): BLOOM 1k 0.3662, Amber shard 0.4616, Amber ckpt
  100->101 0.4659 (with context 0.4201), Pythia-70m 0.6402, Pythia-6.9B 0.5842, Pythia-12B 0.5866, OLMo-7B 0.7237,
  MultiBERTs 0.8051.
- Raw tail as a share of the output (Table 3; `ulp.stats(blob)["raw_tail"]`): BLOOM 1k 24.4 %, Amber 36.0 %,
  Pythia-70m 52.8 %, Pythia-6.9B 48.2 %, Pythia-12B 48.3 %, OLMo-7B 79.7 %, MultiBERTs 82.2 %. The number of tail bits
  depends only on the transform and the symbol definition, not on any choice of (b), so this is the sharpest check.
- Tables and headers are 0.01-0.21 % of the compressed output (App. B).
- Pythia-1B 100k->101k (trained in bfloat16, stored as float16): 0.4319 with the shift, 0.5555 without (Table 10).
- Bits per weight (E.2): 5.270 bfloat16, 9.619 float16, 25.344 float32.

**Speed.** One thread, CPU only, on a Linux virtual machine with 30 vCPUs of an Intel Xeon Platinum 8358 and 222 GiB
of memory (Sec. 4, C.3).
- Table 6, the eight BLOOM 10k pairs, MB/s encode / decode: ULPack 43.2 / 38.9; FM-Delta 45.9 / 50.2; ZipNN 432.4 /
  876.7; XOR+zstd-19 1.89 / 952.2. Table 7 gives the same runs in seconds (ULPack 111.8-116.7 / 125.8-129.6 s per pair).
- Table 8 (v2), ULPack CPU: Pythia-1.4B 45.3 / 41.6; Pythia-6.9B 44.8 / 39.4; Amber-7B 47.0 / 39.0; OLMo-7B 89.5 / 73.6.
  FM-Delta: 47.9 / 52.3; 45.1 / 50.3; 49.3 / 51.7; 71.6 / 77.1.
- v2 adds a GPU version (one NVIDIA A10, byte-identical blobs): 480-994 MB/s encode, 295-554 MB/s decode (Table 8).
- The first Python version: 75-141 / 46-132 MB/s, smaller subsets, on an Apple M-series machine (C.3, D.3).
- Timing protocol: best of two repetitions (C.2); throughput = total payload / total wall time (Table 6 caption).

**Block size.** None. Tables are per tensor. The 64 MiB figure is only how tensors are grouped per call; the 64 KiB
blocks belong to the entropy bound computed for LMC.

**How the other columns were produced** (C.3): FM-Delta = public `ningwanyi/FM-Delta` at commit `23b2d429...`,
`fmd.compress_param(reference, target)` per tensor, header included, bfloat16 passed as float16 views. ZipNN = plain
XOR input with the dtype hint, one thread, fresh copy per timed call. zstd-19 = XOR with bytes grouped by significance.

## Where the project's earlier notes differ from the paper (the paper wins)

1. `paper/mlcodec.tex:123` says the six rows are ULPack's Table 2. True for v1 only; see (d).
2. The notes describe one symbol made of the bit length plus two further bits. The paper codes three symbols in three
   separate streams with chained contexts. With static tables counted on the tensor the ideal cost is the same (chain
   rule), so the notes are right in substance; tables and layout differ.
3. The notes do not mention the modular (wrap-around) displacement in w bits: ULPack's b never exceeds w. Mode 0 of
   `fdl4` uses a wider difference.
4. The notes do not have the shared trailing-zero shift (new in v2) nor the GPU figures (new in v2).
5. The earlier rebuild `research/industry-checkpoints/src/ckc.c`, mode `U`, is not the paper's coder: adaptive binary
   range coder instead of static rANS with sent tables, a non-modular difference, and for every 16-bit input the
   5-bit float16 exponent field (wrong for bfloat16). Its contexts for b, q1, q2 do follow the paper.
6. Confirmed as written: ordered integers as described; symbol and contexts; raw low bits; 39-43 MB/s per thread
   (Table 6); the sign/magnitude variant only estimated at 0.13-1.41 % and not adopted (App. G).

## Test results on this laptop (2026-12-03, i5-12450HX, zig cc -O3)

`python research/finish/ulpack/test_ulp.py`: ALL PASS. 255 + 411 round trips, the shift case, the model against an
independent numpy calculation (tail bits exact in 30 cases), 1000 encodes into buffers of every size up to
`ulp_bound`, 300 damaged blobs with all buffers placed against no-access pages (291 rejected, 9 decoded to other
values - no checksum; none touched memory outside the buffers).

Synthetic pairs, 2^20 values, reference = normal * 0.02 (compressed / raw):

| target = reference moved by | bfloat16 | float16 | float32 |
|---|---|---|---|
| 0 steps | 0.0004 | 0.0002 | 0.0004 |
| 1-2 steps | 0.1457 | 0.1455 | 0.0730 |
| tens of steps | 0.4363 | 0.4359 | 0.2183 |
| thousands of steps | 0.8518 | 0.8515 | 0.4261 |
| unrelated tensor | 0.7804 | 0.8996 | 0.8904 |

One thread on this (busy) laptop, 2^22 values: 16-bit about 90-120 MB/s encode and 100-160 MB/s decode; float32 about
140-170 and 200. These are not the numbers to quote; measure on the server.

Not done here: no run on Linux (only compiled for x86-64 and arm64 Linux with `-std=c99 -pedantic -Wall -Wextra`, no
warnings); gcc not tried; no real checkpoint was coded, so **none of the paper's ratios has been reproduced yet**.
The test prints a digest of 30 blobs that must be the same on every machine: `e9653270e0a7c2938ad72a50cf6e5760`.

## Open doubts about fidelity

1. Frequency precision, lane count, table storage: unknown in the paper. Expected effect on a large tensor: below
   about 0.1 % of the blob, i.e. the 4th digit of a ratio can differ.
2. The shift rule for sparse contexts (b9): bytes, not ratios.
3. Small tensors: per-tensor overhead here is 48 bytes + tables + up to 96 bytes of lane states. The paper's
   overhead on tiny tensors (it loses to FM-Delta on 98 small GPT-2 tensors; 0.0010 on Pythia-1.4B step 0->1) cannot
   be compared without its layout. Models with many small tensors may differ more than large ones.
4. Speed: this code is plain C written for speed within the paper's stage structure; the paper's 43 / 39 MB/s come
   from its own compiled implementation, which we cannot see. Our speed is the speed of our reimplementation, not of ULPack.
