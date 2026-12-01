import shutil, os, glob
R = "C:/tmp/mlcodec-pkg/"
def rw(p, pairs):
    s = open(R + p, encoding="utf-8").read()
    for a, b in pairs:
        assert s.count(a) >= 1, (p, a[:60]); s = s.replace(a, b, 1)
    open(R + p, "w", encoding="utf-8", newline="\n").write(s)
entry = """## 0.2.9 — 2026-11-25

Second version of the 16-bit planes layout: the size lost in 0.2.8 comes back, and both directions get faster.
The 16-bit block modes 7 and 8 changed their byte layout (nothing was published with the 0.2.8 form).

### Changed
- **Size of delta blocks.** The loss in 0.2.8 was traced to the 11-bit code-length limit on an alphabet with a long
  tail (231 symbols in use), not to the shared table as such. Quotients of 64 and above now go to a side list of
  17 bits per value, and every class is fitted to the shared table: starting from the mean bit length minus one, each
  class moves its `k` by -1 / 0 / +1 to whatever is cheapest under the current table, twice, on a sample of 1 in 32.
- **Layout.** The raw plane comes first and is written straight into the output; eight code streams (two groups of
  four); the code-length table lists only the symbols up to the highest one used.
- **Encoder.** The sample is copied out so the choice of `k` and of delta or single runs on a few kilobytes; the delta
  passes work in chunks of 4096 values so the 32-bit scratch stays in the first-level cache; a block coded by one
  thread is written straight into the output buffer.
- **Vector loops.** The four plain loops (split and join for single, difference and its inverse for delta) are written
  with SSE2 and NEON, with a scalar form for the tail and other machines. All three forms give the same bytes.
- **Decoder.** Up to four symbols per table lookup when the codes are short (at least 1.5 symbols per lookup on
  average and a block of 32768 values or more), otherwise a one-symbol loop with fixed output steps.
- Package version 0.2.8 → 0.2.9.

### Measured and rejected
- Eight code streams in flight instead of two groups of four: no gain on Neoverse-N2 (2819 vs 2897 MB/s), slower on
  Xeon 8573C (1582 vs 1847). Removed.
- A code table per `k` instead of one shared table: 0.3 to 0.8 points smaller in a prototype, but it rules out
  multi-symbol lookups. Not built.

### Verified (public GitHub runners, rounds 22 to 24; reports in `benchmarks/results/server-0.2.9/`)
- Address + undefined-behaviour sanitizers: 40 runs of 700 damaged inputs on Linux x86-64 and on aarch64, no report,
  no silently wrong result. Thread sanitizer: 6 runs on each, no report.
- Coded bytes identical on Linux x86-64, Linux aarch64 and macOS arm64 (SSE2, NEON and Apple clang builds), and
  identical between the vector and the scalar build. All six test files pass.
- Phase timings on the servers found the Neoverse-N2 regression of 0.2.8: rebuilding values took 0.38 ns per value
  there against 0.11 on EPYC, because the compiler had not vectorised that loop on ARM.
- One thread, encode / decode MB/s (size). 0.2.8 → 0.2.9 on the machines where both were run:
  - Neoverse-N2, float16 single: 1129 / 2137 → 1390 / 2960 (the removed turbo mode of 0.2.7 gave 550 / 2845);
    bfloat16 single decode 2286 → 4697; float16 delta 506 / 864 → 604 / 1096.
  - float16 delta size 61.44% → 60.81% (0.2.7 fast profile: 60.60%); SmolLM2 fine-tune against its base
    46.87% → 46.04% (0.2.7: 45.19%, ZipNN 54.38%).
- Against ZipNN 0.5.4 on Xeon 6975P-C, same files, one thread: float16 delta 639 / 1010 vs 436 / 786; float16 single
  1553 / 2331 vs 651 / 1602; bfloat16 delta 473 / 781 vs 395 / 640; bfloat16 single 1396 / 3455 vs 699 / 1747.
  Four threads: 1334 / 2654 vs 592 / 1120; 3068 / 5810 vs 1040 / 4712; 977 / 1931 vs 569 / 1036; 3044 / 8306 vs
  1102 / 5076.
- Whole models through the module, ZipNN called once per tensor, same machine, in memory:
  - Pythia-70m, four threads: single 1828 / 3917 vs 1405 / 4824; against the previous step 1097 / 1809 vs 641 / 1146.
  - SmolLM2-360M-Instruct (bfloat16), one thread: single 1038 / 2226 vs 1036 / 2534; against its base 560 / 924 vs
    681 / 894. Four threads: 1937 / 5363 vs 1742 / 5630; 821 / 1760 vs 1000 / 1679.

### Known gaps
- Whole bfloat16 models through the module: decode of a single file is at x0.88 to x0.95 of ZipNN and encode against
  the base at x0.82; the other six figures are level or ahead. Pythia-70m single decode at four threads is x0.81.
- Delta files at the default profile are still 0.2 to 0.9 points larger than the 0.2.7 fast profile.
- In delta mode the two scalar passes (coded byte and raw bits in the encoder, raw bits back to values in the decoder)
  take about 70% of the time. Variable shifts cost three micro-operations each on Intel without BMI2; a run-time
  switch to a BMI2 build of these loops has not been tried.

"""
rw("CHANGELOG.md", [("## 0.2.8 — 2026-11-25", entry + "## 0.2.8 — 2026-11-25")])
rw("pyproject.toml", [('version = "0.2.8"', 'version = "0.2.9"')])
rw("mlcodec/__init__.py", [('__version__ = "0.2.8"', '__version__ = "0.2.9"')])
rw("SPEC.md", [("# mlcodec format specification (draft, 0.2.8)", "# mlcodec format specification (draft, 0.2.9)"),
               ("| fast, 16-bit values | planes: one coded byte per value in four runs, the rest raw (block modes 7 single, 8 delta) |", "| fast, 16-bit values | planes: one coded byte per value in eight runs, the rest raw; delta keeps large values in a 17-bit side list (block modes 7 single, 8 delta; layout as of 0.2.9) |")])
s = open(R + "README.md", encoding="utf-8").read(); open(R + "README.md", "w", encoding="utf-8", newline="\n").write(s.replace("version 0.2.8", "version 0.2.9"))
os.makedirs(R + "benchmarks/results/server-0.2.9", exist_ok=True)
for pat in ("r20_*.txt", "r22_*.txt", "r23_*.txt", "r24_*.txt"):
    for f in glob.glob("C:/tmp/ckpt-pub/results/" + pat): shutil.copy(f, R + "benchmarks/results/server-0.2.9/")
print("docs and version updated")
