import glob, os, shutil
R = "C:/tmp/mlcodec-pkg/"
os.makedirs(R + "benchmarks/results/server-0.2.12", exist_ok=True)
for f in glob.glob("C:/tmp/ckpt-pub/results/r37_result-*.txt"): shutil.copy(f, R + "benchmarks/results/server-0.2.12/")
m = "C:/Users/Sofi Budman/.claude/projects/C--Users-Sofi-Budman/memory/mlcodec-package-state.md"; t = open(m, encoding="utf-8").read()
add = """
## Round 37 + after (2026-11-26): block mode 11 (unchanged values marked) and ref_cast verified; small steps as bytes
- **Round 37 (EPYC 9V45 + Neoverse-N2), source with mode 11 + relaxed fast-profile rule + ref_cast:** ASAN/UBSAN 128 runs of 700 damaged inputs + 126 edge + 264 edge-against-reference runs, TSAN 36 runs, all clean on both; bytes identical on four systems (58 cases); 8 test files pass on four.
- Speed, 1 thread fast, x86 (ARM similar), against 0.2.9: float16 equal to its reference 0.4 -> 17 GB/s encode / 15 GB/s decode (x47 / x29, ZipNN 0.8 / 1.2); 2% changed x5 / x6 (1.25 -> 1.57%, ZipNN 12.9%); 30% changed x3.1 / x2.9 (10.80 -> 11.51%); 30% of rows changed x4.8 / x4.9 AND smaller 22.37 -> 17.81%; 60% changed unchanged speed, +1.7 pts (16.26 -> 18.00) - the cost found.
- Real fine-tunes, fast profile vs compact: same as before within 0.1 except where fine-tunes moved few values by small steps (trantam lr1e-5 fast 9.36% vs compact 6.66%, NuExtract 11.63 vs 8.21).
- **Fix after round 37 (local, bit-exact, not yet on servers):** wrapper threshold 1/3 -> 1/2 unchanged (removes the 60%-changed cost); inner mode 12 "small steps as bytes" (zigzag of the ordered-integer step, prefix-coded byte, >=127 steps to a side list, 1-in-16 sample pre-check). Laptop: 30% changed 11.51 -> 10.55% (compact 10.80), 50% 16.18 -> 15.01 (compact 15.03), 65% 18.77 -> 17.26 (compact 17.23); speed within noise. Windows trap: a variable named `far` breaks the build (windows headers define it empty).
- **ULPack table (fork's run f2, its numbers):** ours compact / fast / ULPack: BLOOM 10k 0.5800 / 0.5861 / 0.5705; 5k 0.5368 / 0.5457 / 0.5267; 1k 0.3287 / 0.3341 / 0.3255; Amber 0.4220 / 0.4351 / 0.4167; MultiBERTs 0.7978 / 0.8003 / 0.7920. **ULPack is smaller on every row by 0.3-1.0 points; we beat FM-Delta and ZipNN on every row; ours ~7-25x faster (their 43 / 39 MB/s one thread).** So "same size, much faster" is FALSE as stated: correct claim = within 1 point of ULPack's size at ~10x its speed. My round 38 is the independent cross-check (casts Pythia to float16 as they do; the fork's Pythia row used float32, not comparable).
"""
if "Round 37 + after (2026-11-26)" not in t:
    open(m, "w", encoding="utf-8", newline="\n").write(t.rstrip("\n") + "\n" + add)
print("saved")
