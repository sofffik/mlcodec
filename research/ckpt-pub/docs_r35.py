import glob, shutil
R = "C:/tmp/mlcodec-pkg/"; p = R + "CHANGELOG.md"; s = open(p, encoding="utf-8").read()
a = '''- **Cost of prediction.** Save 0.86 s → 1.21 / 1.33 / 1.51 s and load 0.59 s → 0.78 / 0.93 / 1.13 s at 1 / 10 / 100
  steps (845 MB, Xeon 6975P-C): the prediction runs in NumPy on one thread.
'''
assert s.count(a) == 1
s = s.replace(a, '''- **Cost of prediction.** With the prediction in the C library (round 35, 845 MB, Xeon 8573C, 1 / 10 / 100 steps):
  load 0.74-0.76 s → 0.79 / 0.81 / 0.94 s (+7 / +8 / +24%), save 1.13 s → 1.36 / 1.34 / 1.49 s (+20 / +19 / +31%).
  In NumPy on one thread (round 32) it was +32-90% on load and +40-75% on save. What is left on the save side is
  mostly the search for a rule on a sample of every tensor, done in Python; not broken down further yet.
''')
b = '''- Package version 0.2.10 → 0.2.11.
'''
assert s.count(b) == 1
s = s.replace(b, '''- Predicted references are computed by the library (`fdl4_predict`: the three kinds and the floor, 4096 values at a
  time) and called from a thread pool. Same bits as the NumPy definition, which stays as `_predict_np` and is tested
  against it with zeros, infinities, NaNs and subnormals. The fused kind stores every NaN it produces as 0x7FC00000:
  x86 and ARM differ in the bits of inf - inf. Round 35: one checksum over 192 calls on Linux x86-64, Linux aarch64,
  macOS arm64 and Windows; address / undefined-behaviour sanitizers clean on both Linux machines.
''' + b)
open(p, "w", encoding="utf-8", newline="\n").write(s)
for f in glob.glob("C:/tmp/ckpt-pub/results/r35_result-*.txt"): shutil.copy(f, R + "benchmarks/results/server-0.2.11/")
m = "C:/Users/Sofi Budman/.claude/projects/C--Users-Sofi-Budman/memory/mlcodec-package-state.md"; t = open(m, encoding="utf-8").read()
add = """
## 0.2.11 state (2026-11-26, rounds 33-35; HEAD on private/mlcodec after this note)
- Version 0.2.11 documented (CHANGELOG, SPEC). Contains: dictionary of low halves (wrapper kind 4), prediction rules read off the data + floor, `predict=False`, narrowing speed fixes, prediction in C (`fdl4_predict`) with a thread pool.
- Round 34, single encode vs 0.2.9 (EPYC 7763 / N2): 16-bit-valued float32 x1.19 / x1.15, bfloat16 kept in float32 x1.02 / x0.98, true float32 x1.03 / x1.12, float16 x1.02 / x0.97; sanitizers clean; bytes equal to round 30 on four systems.
- Round 35, prediction in C, real Pythia checkpoint (Xeon 8573C): load +7 / +8 / +24% at 1 / 10 / 100 steps (was +32-90%), save +20 / +19 / +31% (was +40-75%). Remaining save cost = Python-side rule search per tensor (not profiled). `fdl4_predict` checksum identical on four systems, ASAN/UBSAN clean.
- Fork 2 lossy-resume result (its measurement, memory note lossy-checkpoint-resume-test.md): dropping m + v at 4 mantissa bits + weights at 16 bits costs ~5 training steps on Pythia-70m, checkpoint ~2.4x smaller; with today's build "w 14 bits + v 7 bits + no m" would be ~29% of raw without any new mode (not run). Stricter run pending.
- GPU question (Sofi: "can't we make a better GPU package? CPU+GPU?"): my answer - same job as DFloat11 leaves 2-5 points and unknown speed margin; CPU+GPU as a general accelerator hits the PCIe link (fork measured CPU decode in the model 13-48x slower vs 1.8-3.6x for GPU decode); the principle "place data by when it is needed" is sound; the one unexplored piece with our own advantage is many full fine-tunes of one base as deltas (43-46% of raw vs 70%). Weak point: LoRA already covers most of that demand. Test needs a ~1.4 GB download to the laptop: asked, not yet answered.
"""
if "0.2.11 state (2026-11-26, rounds 33-35" not in t:
    open(m, "w", encoding="utf-8", newline="\n").write(t.rstrip("\n") + "\n" + add)
print("done")
