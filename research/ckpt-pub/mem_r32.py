m = "C:/Users/Sofi Budman/.claude/projects/C--Users-Sofi-Budman/memory/mlcodec-package-state.md"; t = open(m, encoding="utf-8").read()
add = """
## Rounds 31-33 (2026-11-26): rules from the data on a real model; speed loss explained
- **Round 32, real Pythia-70m AdamW checkpoints (Xeon 6975P-C), whole checkpoint % of raw, restored bit for bit, 7 test files pass on four systems:** plain / optimizer rules by name / + rules read off the data: 1 step 35.17 / 30.63 / **29.50**; 10 steps 42.70 / 37.86 / **35.61**; 100 steps 48.73 / 44.72 / **41.46**. The gain of the data rules is all in the WEIGHTS: 23.09 -> 19.68, 33.14 -> 26.40, 42.40 -> 32.63 (my prediction 21 / 28.5 / 34.5 was too cautious). Whole checkpoint alone: 67.59 -> 63.74% (dictionary kind).
- **Cost, not solved:** save 0.86 s -> 1.21 / 1.33 / 1.51 s (+40-75%), load 0.59 -> 0.78 / 0.93 / 1.13 s (+32-90%) for 845 MB. `_predict` runs in NumPy on one thread. Next: move it to C / threads.
- **Speed loss on 16-bit-valued float32 single encode (x0.85-0.92 of 0.2.9): CAUSE FOUND (round 31 bisect + `block_kinds.py`).** Appeared exactly with the first wrappers. All 68 blocks of the Pythia file are narrowed by the GENERAL conversion (block kind 2, scalar f32_to_f16), not the plain IEEE-half test (kind 3): 0.27% of values are subnormal halves, present in every block. On that path the wrapper code ran its three-counter pass first. Two earlier explanations of mine were wrong because I assumed the file took the kind-3 path without checking which block kind it gets. Fix (commit 2188dbd, same bytes): when every sampled value converts, try the conversion before counting. Timing = round 33.
- Follow-up idea, not built: the general conversion and its inverse are scalar (encode ~1.9 ns/value of 2.4 total; decode 2744 MB/s against 8371 for the zero-low-half kind). A vector form would speed this case well beyond 0.2.9.
- Three sessions share the folders: main (codec source, payload, repo main), fork local_3e2db569 (GPU/on-the-fly decode measurement, branch fork-runs), fork 2 local_f4105c5c (lossy checkpoint storage, branch fork2-runs, C:\\tmp\\ckpt-pub\\fork2).
"""
if "Rounds 31-33 (2026-11-26)" not in t:
    open(m, "w", encoding="utf-8", newline="\n").write(t.rstrip("\n") + "\n" + add)
print("saved")
