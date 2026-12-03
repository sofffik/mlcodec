# Block form 14: what it is, what it costs, what it needs before it leaves this branch

**Status: on branch `finish` only. It is a format addition and was not in the brief; it needs the author's word
before it reaches `dev`.** `dev` was fast-forwarded to 831019f, the commit before it.

## What it is

The "raw-plane skew check" of `FINDINGS.md` section 3 (listed there as computed, not built), for the 16-bit case.
The 16-bit coder splits a value into a high plane (exponent byte) that it codes and a low plane (seven mantissa bits
and the sign) that it stores as a raw byte. That is right for trained weights and wrong for values that were
rounded to fewer bits before they were stored. The case that matters: an IEEE half that holds a bfloat16 number
has three zero mantissa bits, and that is what every half-precision file converted from bfloat16 weights holds -
the float file of most GGUF repositories.

Form 14 writes both planes as byte sections with prefix codes (`[14][low plane][high plane]`), for a block of 256
values or more without a reference, when a sample of the block says the low plane costs at most seven bits a
value. Code: `skew16`, `enc_skew16`, `dec_vals16` in `src_c/fdl4.c`; `SPEC.md`; `tests/test_low_plane.py`.
Not covered: 32-bit blocks whose low bits are skewed in other ways than the existing wrappers catch.

## How it was found

Running ggufpacker on the same repository (`PREDICTION_ggufpacker.md`): with the float file inside the container
zstd coded that file to 76.3 % of itself and our coder to 84.4 %, so we lost the whole-repository comparison.

## Measured (free 4-core server, AMD EPYC 9V45; `results/f14_result.txt`; an earlier run on an EPYC 9V74 in
`results/f14_result_dense_sample.txt` gives the same sizes and ratios)

Real file: the 113 F16 tensors of `bartowski/Llama-3.2-1B-Instruct-GGUF`'s f16 file, 2471.5 MB. Two builds of the
same source, with and without the form; every output decoded and compared.

| profile | size, of raw | encode MB/s, 1 / 4 threads | decode MB/s, 1 / 4 threads |
|---|---|---|---|
| fast, before | 0.8478 | 2265 / 4459 | 3511 / 7374 |
| fast, with form 14 | **0.6731** | 1188 / 2325 (0.52x) | 2142 / 4892 (**0.61x / 0.66x**) |
| compact, before | 0.8459 | 901 / 1640 | 1835 / 3407 |
| compact, with form 14 | **0.6731** | 1200 / 2306 (1.33x / 1.41x) | 2174 / 4408 (1.18x / 1.29x) |

So: 20.4-20.6 % smaller in both profiles. In the fast profile it is a size-for-speed trade (decode 0.61x of the
form it replaces: two coded planes instead of one coded and one copied); in the compact profile it is smaller and
faster. Both profiles write the same bytes for such a block.

Control, the bfloat16 weights themselves (146 tensors, 2471.6 MB): size 0.6653 / 0.6629, unchanged; decode
0.98-1.01x; encode 1.01-1.04x. 33 small tensors (normalisation weights) do take the form, for 0.01 MB in total.
A first version sampled 64 values of every 1024 and cost the fast profile 12-14 % of its encode speed on this
control; the shipped rule samples about 4096 values of a large block and writes the same bytes (226 of 226 and
292 of 292 encodings compared on the server).

Against the prediction written in `f14_job.py` before the run: size 66-67.5 % - held (67.3). Decode against the
fast form 0.5-0.8x - held (0.61). Decode against the compact form 2-4x - WRONG (1.18-1.29x): the compact coder's
single-plane form decodes at 1.8 GB/s on this file, not the 0.3-0.5 GB/s of its delta forms that I had in mind.
Encode against fast 0.7-1.2x - WRONG (0.52x): two prefix-coded planes are two histogram and code passes where
the old form had one and a copy.

## Checks

- `tests/test_low_plane.py`: sizes around every switch-on point, zeros, mixtures, a float32 tensor of such
  values, 404 damaged streams (404 rejected, 0 wrong). All 20 test files pass on the laptop.
- Four platforms (Linux x86-64 and ARM64, macOS ARM64, Windows; `results/form14_fourplatforms_*.txt`): the digest
  of coded bytes of fixed inputs is 1895f43b1dba48bd on all four and on the laptop; 20 of 20 test files on Linux
  x86-64, 19 of 20 elsewhere (the missing one needs torch, as in every earlier round).
- Address and undefined-behaviour sanitizers (gcc, Linux x86-64): 0 reports over five test files, the fuzz file
  among them.
- A defect found on the way by `tests/test_checkpoint_parts.py` and fixed before the first push of the form: the
  first version kept its low plane in a scratch buffer the dictionary wrapper also uses.

## What it changes for others

- A reader built before this commit reports a form-14 block as damaged. Files written before it still read.
- `mlcodec.compress` of a half-precision tensor that holds bfloat16 values now writes about 67 % where it wrote
  84.5 %. In a GGUF container that is the F16 seat: the container of a repository whose float file stays inside
  gets about 2 points of raw smaller (`PREDICTION_ggufpacker.md`, outcome).
- Blocks coded against a reference are untouched (same bytes on 20 of 20 test blocks).

## Kind 1, added later the same day

The same block form got a second kind for the compact profile: the top three mantissa bits coded together with the
exponent (the measured 0.065-0.078 bit a value of `research/codec_free/wctx_result.txt`). On the eight bfloat16 files
of round 58b: 0.61-0.80 % smaller, 0.62-0.92 points below ZipNN, compact decode 0.64-0.67x of what it was. Kind 0
now carries its kind byte. Details and outcome: `PREDICTION_joint.md`. Four platforms again: digest 6d5ff9fc0688b7e1
everywhere. Repository effect (`PREDICTION_ggufpacker.md`): with the float file inside the container, the Llama and
Qwen repositories go from 12.21 / 10.36 % to 9.72 / 8.25 % of raw, below ggufpacker's 11.26 / 9.51 %.
