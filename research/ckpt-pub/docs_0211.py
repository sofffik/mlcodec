import shutil, glob, os
R = "C:/tmp/mlcodec-pkg/"
def sub(path, a, b):
    s = open(R + path, encoding="utf-8").read(); assert s.count(a) == 1, (path, a[:60], s.count(a)); open(R + path, "w", encoding="utf-8", newline="\n").write(s.replace(a, b))
sub("pyproject.toml", 'version = "0.2.10"', 'version = "0.2.11"')
sub("mlcodec/__init__.py", '__version__ = "0.2.10"', '__version__ = "0.2.11"')
sub("README.md", "Status: local prototype, version 0.2.10.", "Status: local prototype, version 0.2.11.")
sub("SPEC.md", "# mlcodec format specification (draft, 0.2.10)", "# mlcodec format specification (draft, 0.2.11)")
sub("SPEC.md", '''  `c` must lie strictly between 0 and 1. Every operation is one IEEE operation with one rounding, so every machine
  rebuilds the same reference. The writer uses these for optimizer running averages (`exp_avg_sq`, `square_avg`,
  `exp_avg`) when both checkpoints carry the optimizer's step count, and only when a sample shows the prediction is
  cheaper than the plain reference.''', '''  `c` must lie strictly between 0 and 1. An optional `floor` (from 0.2.11; a positive float32 value as hex) is applied
  last: `reference = max(reference, floor)`. Every operation is one IEEE operation with one rounding, so every machine
  rebuilds the same reference. The writer takes candidates from two places: the optimizer's own rule for recognised
  state (`exp_avg_sq`, `square_avg`, `exp_avg`, when both checkpoints carry the step count), and, from 0.2.11, a rule
  read off the data of any float32 tensor of 65536 values or more ("at least 5% of a sample was multiplied by one
  number"). A prediction is used only when a sample shows it is cheaper than the plain reference.''')

entry = '''## 0.2.11 — 2026-11-26

Two holes closed. Fine-tuned weights stored alone no longer lose to byte-wise coders, and the prediction of
checkpoint state no longer depends on the optimizer being Adam or on tensor names. One new kind of the mixed-width
wrapper (kind 4) and one new optional field of the prediction record (`floor`); files written by 0.2.10 read as before.

### Added
- **Low halves from a dictionary (block mode 10, kind 4).** A 32-bit block in which the low 16 bits of many values
  come from a small set (up to 255 values) is split by a bitmap; those values are stored as their high half plus a
  dictionary index. Kind 1 of 0.2.10 was the special case "dictionary = {0}". The case that led to it: weights
  that started as 16-bit numbers and were never touched by training are still multiplied by the weight-decay factor
  every step, so after N steps they are no longer 16-bit numbers, but their low halves take a handful of values
  (18 on the Pythia-70m embedding after 1100 AdamW steps; the claim was checked by replaying the 1100 float32
  multiplications: 100.0000% of 11.2 M values reproduced bit for bit, `benchmarks/why_untouched_weights.py`).
- **Prediction rules read off the data** (`torch_save(..., prev=...)`). For every float32 tensor of 65536 values or
  more a sample of the changed values is examined: when at least 5% of the sample was multiplied by one number, that
  number becomes a candidate prediction, as one multiplication, as K float32 multiplications or as K fused steps
  (K = the step gap when the checkpoints state it, else 1; the float32 constant is the one of five neighbours that
  reproduces most sampled values bit for bit). No optimizer names are involved. This catches weights under AdamW
  weight decay, momentum buffers of SGD and RMSprop, Adadelta's accumulators, ASGD, and Adamax.
- **`floor` in prediction records.** Adamax keeps `max(beta2 * u, eps)`: half of its values sit on eps and never
  move, and a plain multiplication spoiled them (the prediction was, rightly, rejected). With the floor the rule is
  `max(decayed value, floor)`.
- `torch_save(..., predict=False)` codes against the earlier values only.
- `benchmarks/optimizer_survey.py`: every optimizer of the installed PyTorch on one toy model, per state tensor.

### Changed
- Narrowing of 32-bit blocks whose values are 16-bit floats: a block whose first 64 values have zero low halves is
  tested for that kind at once; when every sampled value converts to a 16-bit float, the general conversion is tried
  before the wrappers' counting pass. Cause of the 12-15% loss of 0.2.10 on 16-bit-valued float32 (rounds 28-31):
  every block of the Pythia-70m file holds subnormal halves (0.27% of the values), so no block passes the plain
  IEEE-half test, and on the general path the counting pass ran first. Same bytes.
- Package version 0.2.10 → 0.2.11.

### Verified (public GitHub runners, rounds 29 to 33; reports in `benchmarks/results/server-0.2.11/`)
- Address + undefined-behaviour sanitizers, round 30: 80 runs of 700 damaged inputs and 126 runs on edge sizes on
  Linux x86-64 and on aarch64, thread sanitizer 22 runs on each: no report, no silently wrong result. Round 33
  (narrowing change): 52 runs of 300 damaged inputs on each, none failed.
- Coded bytes identical on Linux x86-64, Linux aarch64, macOS arm64 and Windows x86-64 (34 cases in round 30, 26 in
  round 33, where every case also equals the round-30 source). All seven test files pass on the four systems.
- **Fine-tuned Pythia-70m weights taken alone: 82.15% → 70.75% (ZipNN 0.5.4: 72.84%).** Files built from real
  weights, 30 M values, fast profile, one thread on EPYC 9V45, size and encode / decode MB/s: 43% of the rows
  16-bit-origin after weight decay 83.92% → 67.13%, 1113 / 1918 (ZipNN 74.69%, 526 / 1344); every value of that kind
  82.04% → 44.84%, 1331 / 2366 (49.00%, 598 / 1677); 8-bit weights times a scale 82.98% → 48.52%, 1089 / 2253
  (54.17%, 543 / 1379).
- **Real AdamW checkpoints of a Pythia-70m fine-tune** (weights + both moments, 845 MB), against an earlier one, fast
  profile, % of raw tensor bytes, restored bit for bit. Plain reference / optimizer rules by name (0.2.10) / plus
  rules read off the data: 1 step apart 35.17 / 30.63 / 29.50; 10 steps 42.70 / 37.86 / 35.61; 100 steps
  48.73 / 44.72 / 41.46. The added gain is in the weights: 23.09 → 19.68, 33.14 → 26.40, 42.40 → 32.63.
  The whole checkpoint alone: 67.59 → 63.74.
- Toy model (embedding 20000 x 64, half of the rows never used), 10 steps apart, tensor against its earlier version,
  plain → predicted: AdamW weights 36.3 → 6.8%; SGD momentum buffer 39.4 → 13.5%; SGD with weight decay, weights
  44.5 → 7.9%; Adamax `exp_inf` 28.6 → 0.02%; RMSprop `momentum_buffer` 39.4 → 11.0%, `grad_avg` 33.7 → 0.5%;
  Adadelta 39.3 → 10.8%; ASGD 16.9 → 1.5%. Unchanged where no rule exists (dense layers, Adagrad, Rprop, Adam with
  coupled weight decay).
- Share of optimizer state that training does not touch (second moments equal to the exact replay), same fine-tune:
  39.9 / 37.3 / 35.2% of the whole state over 1 / 10 / 100 steps; the input embedding (37% of the parameters)
  99.8 / 98.9 / 94.8%, all other tensors 5.3 / 1.9 / 0.8%.
- Single encode of 16-bit-valued float32 against 0.2.9, one thread, round 33: fast x1.10 (EPYC 9V74) and x1.15
  (Neoverse-N2), compact x1.03 and x1.07 (0.2.10: x0.85-0.92).

### Known gaps
- **Cost of prediction.** Save 0.86 s → 1.21 / 1.33 / 1.51 s and load 0.59 s → 0.78 / 0.93 / 1.13 s at 1 / 10 / 100
  steps (845 MB, Xeon 6975P-C): the prediction runs in NumPy on one thread.
- Exact replay stops at 256 steps (64 for the fused form); beyond that only the one-multiplication prediction is
  used. SGD stores no step count, so its momentum buffer gets the one-multiplication form only.
- bfloat16 kept in float32, single encode: x0.89-0.95 of 0.2.9 in round 33; the change that tests zero low halves at
  once is in the source and gives the same bytes, its timing is round 34.
- Zeroed low mantissa bits are still paid for in four places (16 kept bits: 4 bits lost per value; 8: 2; 4: 3; 0: 7),
  because raw parts are stored as they are. One change would cover them (code a raw part by its statistics when a
  sample shows it is not random); it matters only for truncated or quantized data.
- 8-bit weights times a scale have 255 distinct values in all; a dictionary of whole values would do far better than
  the 48.5% the low-half dictionary gives.
- The general conversion of 16-bit floats inside float32 (subnormals included) and its inverse are scalar loops:
  decode 2.0-2.7 GB/s against 6.4-8.4 GB/s for the zero-low-half kind.

'''
s = open(R + "CHANGELOG.md", encoding="utf-8").read()
assert "## 0.2.11" not in s
i = s.index("## 0.2.10")
open(R + "CHANGELOG.md", "w", encoding="utf-8", newline="\n").write(s[:i] + entry + s[i:])
os.makedirs(R + "benchmarks/results/server-0.2.11", exist_ok=True)
for f in glob.glob("C:/tmp/ckpt-pub/results/r33_result-*.txt"): shutil.copy(f, R + "benchmarks/results/server-0.2.11/")
print("docs written")
