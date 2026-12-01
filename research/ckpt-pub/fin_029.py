p = "C:/tmp/mlcodec-pkg/CHANGELOG.md"; s = open(p, encoding="utf-8").read()
a = "- Coded bytes identical on Linux x86-64, Linux aarch64 and macOS arm64 (SSE2, NEON and Apple clang builds), and"
assert s.count(a) == 1
s = s.replace(a, "- Coded bytes identical on Linux x86-64, Linux aarch64, macOS arm64 and Windows x86-64 (SSE2 and NEON builds), and")
open(p, "w", encoding="utf-8", newline="\n").write(s)
m = "C:/Users/Sofi Budman/.claude/projects/C--Users-Sofi-Budman/memory/mlcodec-package-state.md"; t = open(m, encoding="utf-8").read()
add = """
## Update 2026-11-25 (later): 16-bit work, package 0.2.9 (unpublished)
- 16-bit values (float16, bfloat16, 16-bit values inside float32) at levels 0/2 now use a "planes" layout: one prefix-coded byte per value in 8 contiguous runs + raw plane; delta uses k per class (fitted to one shared table on a 1/32 sample), quotients >= 64 in a 17-bit side list. Decoder takes up to 4 symbols per lookup. SSE2 + NEON loops with scalar fallback. Compact profile (level 1) and 32-bit paths untouched. Backups of intermediate sources: `C:\\tmp\\mlcodec-pkg-backup-0.2.7`, `-0.2.8`, `-planes2`, `-planes3`.
- Round 24 (Xeon 6975P-C, 1 thread, vs ZipNN): float16 single 1553/2331 vs 651/1602, delta 639/1010 (60.81%) vs 436/786 (67.92%); bfloat16 single 1396/3455 vs 699/1747, delta 473/781 (43.1%) vs 395/640 (52.7%). Whole SmolLM2 bf16 through the module: single 1038/2226 vs 1036/2534, vs base 560/924 (46.04%) vs 681/894 (54.38%). So the 2.2-3.6x gap of 0.2.7 is closed to parity; remaining: module-level bf16 single decode x0.88-0.95, delta encode x0.82.
- Lessons: (1) size loss in the first planes version came from the 11-bit code-length limit on a long-tailed alphabet, not from sharing one table; found by comparing the codec's table cost with unlimited Huffman on one block. (2) ARM regression was an un-vectorised loop; found only by phase timings run ON the ARM server (clock_gettime probes), my first guess (double-symbol loop) was wrong. (3) 8 streams in flight gave nothing (ARM) or hurt (Xeon). (4) The laptop was useless for timing all day (same code varied 3x); only server A/Bs count.
- Model-size test (round 20, OLMo-2 1B/7B/13B/32B, fp32): delta size does NOT improve with model size (72.5-73.6% at 1000 steps apart, late training); it depends on step distance (10000 steps 77%, 1000 steps 73%, 50 steps 65.6%, 10 steps 62.7%, 1 step 58.1%; ZipNN 79/77/71.4/69.1/64.8%) and training stage (later = smaller). Single file is always ~83.1-83.3%.
"""
if "16-bit work, package 0.2.9" not in t:
    open(m, "w", encoding="utf-8", newline="\n").write(t.rstrip("\n") + "\n" + add)
print("changelog line fixed, memory updated")
