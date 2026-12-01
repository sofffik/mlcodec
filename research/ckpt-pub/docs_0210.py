import re, shutil, glob, os
R = "C:/tmp/mlcodec-pkg/"
def sub(path, a, b, count=1):
    s = open(R + path, encoding="utf-8").read(); assert s.count(a) >= 1, (path, a[:60]); s = s.replace(a, b, count); open(R + path, "w", encoding="utf-8", newline="\n").write(s)

sub("pyproject.toml", 'version = "0.2.9"', 'version = "0.2.10"')
sub("mlcodec/__init__.py", '__version__ = "0.2.9"', '__version__ = "0.2.10"')

s = open(R + "SPEC.md", encoding="utf-8").read()
i = s.index("  and optionally `pred` (from 0.2.10)"); j = s.index("- `others_off`", i)
s = s[:i] + '''  and optionally `pred` (from 0.2.10), a prediction record. When present, the reference of this float32 tensor is
  not the earlier tensor itself but a prediction computed from it:

  | `kind` | fields | reference |
  |---|---|---|
  | `pow` | `c`: float64 as a C99 hex string | `float32(float64(x) * c)` |
  | `mul32` | `c`: a float32 value as hex, `steps` 1..256 | `x` multiplied by `float32(c)` in float32, `steps` times |
  | `fma` | `c`: a float32 value as hex, `steps` 1..64 | `steps` times `x = float32(float64(x) - c * float64(x))` |

  `c` must lie strictly between 0 and 1. Every operation is one IEEE operation with one rounding, so every machine
  rebuilds the same reference. The writer uses these for optimizer running averages (`exp_avg_sq`, `square_avg`,
  `exp_avg`) when both checkpoints carry the optimizer's step count, and only when a sample shows the prediction is
  cheaper than the plain reference. A reader that ignores `pred` fails the block checksum; a record with an unknown
  kind or out-of-range fields is rejected.
''' + s[j:]
open(R + "SPEC.md", "w", encoding="utf-8", newline="\n").write(s)

entry = '''## 0.2.10 — 2026-11-26

Training checkpoints: what plain weights do not have. Exact zeros and 16-bit numbers inside 32-bit tensors are now
marked instead of being paid for in full, and the checkpoint writer predicts the optimizer's running averages from
the earlier checkpoint. Two new block modes (9, 10) and one new footer field (`pred`); a 0.2.9 reader rejects such
files as damaged rather than misreading them. Nothing was published with the 0.2.9 form.

### Added
- **Zero wrapper (block mode 9).** A bitmap of the non-zero values, then an ordinary block holding only those.
  Used when exact zeros are at least 1/32 of a 16-bit block or 1/48 of a 32-bit block. Minus zero is not a zero.
- **Mixed-width wrapper (block mode 10).** A 32-bit block in which some values, but not all, are exactly 16-bit
  numbers (zero low half, or an exact IEEE half) is split by a bitmap into a 16-bit part and a 32-bit part.
  Both wrappers apply to blocks coded without a reference; with a reference the difference coder already handles
  these values.
- **Prediction of optimizer state in `torch_save(..., prev=...)`.** For Adam / AdamW `exp_avg_sq` and `exp_avg`
  and RMSprop `square_avg`, the reference is not the earlier tensor but what the optimizer would have made of it
  with a zero gradient: the optimizer's own float32 multiplication replayed step by step (bit-exact for every value
  the gradient did not touch), or one multiplication by the decay to the power of the step gap. The choice is made
  per tensor on a sample of 32768 values, the plain reference is kept when it is as good, and the record of what
  was used is stored with the tensor. Loading needs nothing but the same earlier checkpoint.
- AVX2 / BMI2 loops for the 16-bit delta encoder, chosen at run time by the library's own CPU detection
  (`FDL4_SCALAR=1` switches them off; `fdl4_cpu_level()`); the delta code table is built from the sample.
- `tests/test_checkpoint_parts.py`: zeros, mixed widths, minus zero, sizes around the switch-on point and a block
  edge, prediction records (replay exactness, rejection of bad records), a real `torch.optim.AdamW` round trip.

### Changed
- Before counting zeros and 16-bit values over a whole block, the encoder looks at 64 values out of every 1024 and
  counts only when that sample says it may pay. The unconditional count of the first version cost 6-20% of single
  encode on plain data (round 27); with the sample plain float32 encodes at x1.07-1.12 of 0.2.9 (round 28).
- Split and join loops of the wrappers handle eight values at a time, with one test for a group of one kind.
- `always_inline` on the raw-bit loop: the 6% delta-decode loss on Neoverse-N2 seen in round 25 is gone (x1.00).
- Package version 0.2.9 → 0.2.10.

### Verified (public GitHub runners, rounds 27 and 28; reports in `benchmarks/results/server-0.2.10/`)
- Address + undefined-behaviour sanitizers: 56 runs of 700 damaged inputs plus 70 runs on edge sizes (1 to 70001
  values; all zeros, one non-zero, minus zeros, mixed) on Linux x86-64 and on aarch64, both rounds: no report, no
  silently wrong result. Thread sanitizer: 14 runs on each, no report.
- Coded bytes identical on Linux x86-64, Linux aarch64, macOS arm64 and Windows x86-64 (22 cases, both profiles),
  and identical between rounds 27 and 28. All seven test files pass on the four systems.
- Size, % of raw, fast profile (ZipNN 0.5.4 in brackets). Files built from real weights (OLMo-2 7B float32,
  Pythia-70m 16-bit-valued), 30 M values each:
  - float32 with 31% zero rows: 83.48 → 57.71 (68.68); 37% of rows 16-bit-valued: 83.91 → 68.19 (74.68);
    both: 84.46 → 55.07 (66.68); half of the values zero at random places: 82.21 → 44.70 (53.91);
    bfloat16 with 30% zero rows: 65.53 → 45.78 (56.14).
  - Real AdamW state of a Pythia-70m fine-tune (1100 steps), each array alone: first moments 83.8 → 60.2 (64.1),
    second moments 84.5 → 60.8 (62.6).
- Speed where a wrapper is used, Xeon 6975P-C, one thread, fast, encode / decode MB/s: zero rows 935 / 2351
  (ZipNN 434 / 810), mixed widths 831 / 2035 (469 / 994), both 703 / 1945 (432 / 838), bfloat16 zero rows
  1002 / 2958 (612 / 954). Against 0.2.9 on the same files (which did not shrink them): encode x0.68-0.89,
  decode x0.80-0.99.
- Whole checkpoint (weights + both moments, 845 MB) against an earlier one, fast profile, % of raw tensor bytes,
  restored bit for bit: 1 step apart 35.17 → 30.63, 10 steps 42.70 → 37.86, 100 steps 48.73 → 44.72.
  By part at 10 steps: second moments 40.60 → 29.68, first moments 54.31 → 50.70, weights unchanged (33.14).
  Cost: save 0.83-0.87 s → 1.05-1.24 s, load 0.56-0.59 s → 0.69-0.87 s (the prediction runs in NumPy on one thread).

### Known gaps
- **Fine-tuned weights taken alone: 82.15% against ZipNN 72.84%.** Unchanged by this version. Measured cause
  (round 28): the 31% of weights the training never touched started as 16-bit numbers and only went through weight
  decay, so their low 16 bits are almost a function of the high bits (middle byte 3.98 bits of 8, low byte 0.99);
  the weights that were trained have nothing to gain (8.00 / 8.00). The float32 single mode stores the low bits
  raw. Against an earlier checkpoint or the base model the same weights code at 23-42%.
- 16-bit-valued float32, single: encode x0.84-0.87 of 0.2.9 in round 28. A fix (the cheap whole-block check first
  when the sample is all of one narrow kind) is in the source, gives the same bytes, and is not yet timed on a server.
- The exact replay for first moments (`fma`) matches what PyTorch computes with a fused multiply-add; on a machine
  or version that computes it otherwise the writer falls back to the one-multiplication prediction by itself.
- The prediction is not applied to the weights themselves (momentum prediction measured in round 26: 23.0 → 16.4%
  at 1 step, little at 100).

'''
s = open(R + "CHANGELOG.md", encoding="utf-8").read()
assert "## 0.2.10" not in s
i = s.index("## 0.2.9")
open(R + "CHANGELOG.md", "w", encoding="utf-8", newline="\n").write(s[:i] + entry + s[i:])

os.makedirs(R + "benchmarks/results/server-0.2.10", exist_ok=True)
for f in glob.glob("C:/tmp/ckpt-pub/results/r28_result-*.txt"): shutil.copy(f, R + "benchmarks/results/server-0.2.10/")
print("docs written")
