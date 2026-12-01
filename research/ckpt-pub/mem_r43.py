m = "C:/Users/Sofi Budman/.claude/projects/C--Users-Sofi-Budman/memory/mlcodec-package-state.md"; t = open(m, encoding="utf-8").read()
add = """
## Rounds 42, 43, 45, 46 (2026-11-26, night): below ULPack on their whole table
- **Round 43 (my independent run of ULPack's Table 2 with mode 13, decoder before the table change), compact vs ULPack:** BLOOM 10k (8 pairs) 0.5504 vs 0.5705; BLOOM 5k (8) 0.5126 vs 0.5267; BLOOM 1k (3) 0.3221 vs 0.3255; Amber 0.4095 vs 0.4167; MultiBERTs 0.7820 vs 0.7920; Pythia-70m 0.5994 vs 0.6012. **Smaller on all six rows, by 0.2-2.0 points.** Agrees with the fork's f7 per pair. My prediction was "5 of 6 by 0.1-0.3". One thread on the eight BLOOM 10k pairs: compact 257 / 339 MB/s encode / decode, fast 161 / 625; ULPack's paper 43.2 / 38.9 (their Xeon 8358, not our runner: not a same-machine comparison). ULPack has no public code.
- **Round 46 (same job, x86 + ARM):** per-symbol tables in the mode 13 decoder: decode x1.11-1.22 on x86, x1.15-1.25 on ARM on every compact row with a reference; same bytes; sanitizers clean. The fork's suspected cause (per-value arithmetic) was right.
- **Round 45 (source 0a9819f, four systems, sanitizers, 58 byte-identical cases, 8 test files):** clean. Real fine-tunes as served, fast / compact %: Qwen-0.5B-Instruct 47.05 / 44.57; NuExtract 11.63 / 7.86; SmolLM2-Instruct 46.05 / 43.74; YarnGPT2 44.03 / 39.54; smol-sft 19.34 / 18.27; WikiSQL 35.06 / 33.70; lr1e-5 9.36 / 6.26; lr1e-4 20.16 / 19.13; lr5e-5 16.27 / 14.39; Qwen-1.5B-Instruct 28.41 / 27.35. Fast is back at the round 39 level (the round 40 regression is gone), compact improved by 0.3-4 points. Decode on 4 threads: fast ~1500-1700 MB/s, compact ~570-680.
- For the "auto" profile: compact pays only when storage is slower than (size gap) x ~960 MB/s on 4 threads, i.e. 10-45 MB/s for these models.
- Round 42 (mode 13 before the maxbits fix): clean; superseded by 45/46.
- NOT yet server-verified: commit 6e28def (Python only: ref_dir, lazy materialisation, trim). C source unchanged since 5039cf1 = round 46.
"""
if "Rounds 42, 43, 45, 46" not in t:
    open(m, "w", encoding="utf-8", newline="\n").write(t.rstrip("\n") + "\n" + add)
print("saved")
