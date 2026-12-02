# Run 7: unknown-type parser (5ef2b8e) + two speed fixes (758758a) - BEFORE the run
Repos: prism-ml/Ternary-Bonsai-2-9B-gguf (4 files were "rejected, stored whole" in runs 3 and 6) and
HauhauCS/Gemma4-12B-QAT (nothing predicted there; rebuild fell 160 -> 40 MB/s between run 3 and run 6).
1. Ternary size. Run 6: 82.06 %. If PQ2_0-MTP-Q8_0 shares its PQ2_0 tensors byte for byte with PQ2_0 (my guess, 60 %):
   that file 83.75 % -> 8-15 %, repo 66-69 %. If they were requantised separately (40 %): repo 81-83 %, no gain.
   PTQ1_0 and Q2_0 stay 80-98 % either way (their own types, nothing to predict from).
2. Ternary pack speed: 3 MB/s -> >= 40 MB/s (no file goes through the one-thread level-19 path any more).
3. HauhauCS size: 95.3 % unchanged.
4. Rebuild speed, the open question. unpack_ab.py: one 2 GB seat-only file, v4 and v5 unpack interleaved, to disk and to RAM.
   If v5 ~= v4 (within 20 %) on both: the run-6 slowdown was the machine's disk, not the code, and HauhauCS rebuild should
   come back above 100 MB/s or stay low together with v4. If v5 is >= 1.5x slower than v4: a code defect I have not found.
   My guess: disk (65 %), because on Linux pre-sizing is free and the profile shows no other difference.
Decision: (1) only tells how much the parser change is worth on fork quants; (4) decides whether v5 unpack needs more work
before the rebuild speeds in the table can be quoted.

## Outcome (2026-12-02, free 4-core runners, AMD EPYC 9V74, code 3f7391a; raw output in out_gguf7_free/)
1. HELD: Ternary-Bonsai 82.06 % -> 66.24 % (predicted 66-69 % if the tensors are shared; they are: the PQ2_0 file is
   99.5 % links, 0.03 % of its size). PTQ1_0 98.0 % and Q2_0 82.3 % stay, as predicted.
2. HELD: Ternary pack 3 -> 123 MB/s (predicted >= 40); rebuild 28 -> 117 MB/s.
3. HELD: HauhauCS 95.29 %, unchanged.
4. HELD (my 65 % guess): v5 unpack = v4 unpack on the same machine, 483 vs 485 MB/s to disk and 437 vs 438 MB/s to RAM.
   The run-6 slowdown was that machine's disk, not the container version. HauhauCS rebuild 95 MB/s on 4 cores
   (run 3: 160 on 8 cores, run 6: 40 on 8 cores).
All 11 repositories with the Ternary figure replaced (computed from measured parts, not one run): 43.40 % -> 41.5 %.
