import shutil, os, glob
R = "C:/tmp/mlcodec-pkg/"
def rw(p, pairs):
    s = open(R + p, encoding="utf-8").read()
    for a, b in pairs:
        assert s.count(a) >= 1, (p, a[:60]); s = s.replace(a, b, 1)
    open(R + p, "w", encoding="utf-8", newline="\n").write(s)
entry = """## 0.2.8 — 2026-11-25

A new layout for 16-bit values (float16, bfloat16, and float32 files whose values are 16-bit) at the
default profile. The compact profile and the 32-bit paths are unchanged.

### Changed
- **16-bit "planes" layout (block modes 7 and 8)** replaces the interleaved fast modes and the turbo
  modes for 16-bit values. One prefix table codes one byte per value; everything else is a raw plane.
  - Single: the coded byte is the exponent field (bits 7..14), the raw byte is the low 7 bits and the sign.
  - Delta: `z = zigzag(ord(t) - ord(r))`, `k` comes from a per-class table (class = bits 7..14 of the
    reference, `k` = mean bit length of `z` in the class minus 1 or 2, estimated from every 16th value),
    the coded byte is `min(z >> k, 255)`, the low `k` bits are packed raw, rare large values keep their
    whole `z` in a side list.
  - The coded bytes are cut into four runs, each its own bit stream. The decoder keeps four streams in
    flight and takes up to two symbols per table lookup; the encoder puts four codes into the bit buffer
    per store. In delta mode `k` depends on the reference only, so the raw bit positions do not wait for
    the code streams, and the last step (difference back to a value) is a plain vectorisable loop.
- Level 2 ("turbo") is now the same as level 0 for 16-bit values. 16-bit block modes 2 to 5 are no longer
  written or read (nothing was published with them).
- Package version 0.2.7 → 0.2.8.

### Verified (public GitHub runners, round 19; reports in `benchmarks/results/server-0.2.8/`)
- Address + undefined-behaviour sanitizers: 36 runs of 700 damaged inputs on Linux x86-64 and on aarch64,
  no report, no silently wrong result. Thread sanitizer: 6 runs on each, no report.
- Coded bytes of four generated cases identical on Linux x86-64, Linux aarch64, macOS arm64 and Windows.
  All six test files pass on the four systems.
- One thread, Xeon 6975P-C, encode / decode MB/s (size), Pythia-70m in 16-bit form:
  - single: 0.2.7 fast 625 / 1284 (83.85%), 0.2.7 turbo 665 / 2174 (83.87%), **0.2.8 1249 / 2341 (83.85%)**,
    ZipNN 665 / 1635 (83.78%).
  - against the previous step: 0.2.7 fast 366 / 595 (60.60%), 0.2.7 turbo 538 / 1006 (65.37%),
    **0.2.8 498 / 909 (61.44%)**, compact 312 / 398 (60.32%), ZipNN 442 / 794 (67.92%).
- Four threads, same machine: single 2627 / 5828 vs ZipNN 1077 / 4761; delta 1026 / 2063 vs 608 / 1148.
- Whole models through the module, ZipNN called once per tensor, four threads, in memory:
  - Pythia-70m (16-bit values in float32): single 1831 / 3819 vs 1052 / 4127; delta 974 / 1660 vs 649 / 1167.
  - SmolLM2-360M-Instruct (bfloat16): single 1579 / 4326 vs 1712 / 5615 (66.55% vs 67.19%); against its
    base 724 / 1553 vs 1124 / 1692 (46.87% vs 54.38%). In 0.2.7 these were 630 / 1737 and 334 / 797 on
    another machine, against ZipNN 1863 / 4383 and 1210 / 1752.

### Costs and known gaps
- Delta files at the default profile are larger than in 0.2.7: 61.44% vs 60.60% on Pythia-70m and
  46.87% vs 45.19% on the SmolLM2 fine-tune. The reason is one shared code table instead of one per
  class. The compact profile is unchanged (60.32% on Pythia-70m).
- bfloat16 whole models are still behind ZipNN in three places: single decode x0.77, delta encode
  x0.64-0.72, delta decode x0.92. Encode of a single file is about even.
- On Neoverse-N2 single decode is slower than the removed turbo mode was (2144 vs 2845 MB/s on one
  thread); encode doubled (1132 vs 550).
- 16-bit single files: ZipNN's file is 0.07 points smaller (83.78% vs 83.85%); compact gives 83.70%.

"""
rw("CHANGELOG.md", [("## 0.2.7 — 2026-11-25", entry + "## 0.2.7 — 2026-11-25")])
rw("pyproject.toml", [('version = "0.2.7"', 'version = "0.2.8"')])
rw("mlcodec/__init__.py", [('__version__ = "0.2.7"', '__version__ = "0.2.8"')])
rw("SPEC.md", [("# mlcodec format specification (draft, 0.2.7)", "# mlcodec format specification (draft, 0.2.8)"),
               ("| turbo | 16-bit: low byte raw, high part coded |", "| fast, 16-bit values | planes: one coded byte per value in four runs, the rest raw (block modes 7 single, 8 delta) |")])
s = open(R + "README.md", encoding="utf-8").read(); open(R + "README.md", "w", encoding="utf-8", newline="\n").write(s.replace("version 0.2.7", "version 0.2.8"))
os.makedirs(R + "benchmarks/results/server-0.2.8", exist_ok=True)
for f in glob.glob("C:/tmp/ckpt-pub/results/r19_*.txt"): shutil.copy(f, R + "benchmarks/results/server-0.2.8/")
print("docs and version updated")
