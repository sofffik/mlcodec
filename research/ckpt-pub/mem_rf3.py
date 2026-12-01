m = "C:/Users/Sofi Budman/.claude/projects/C--Users-Sofi-Budman/memory/mlcodec-package-state.md"; t = open(m, encoding="utf-8").read()
add = """
## Sign-flip symbol (variant D): estimate on ULPack rows + working prototype (2026-11-26, fork runs 6-7; results\\f6_result-ubuntu-latest.txt; prototype C:\\tmp\\ckpt-pub\\fork\\proto\\patch.py on a COPY of src_c at be94bd3)
- ESTIMATE (ideal entropy + 12 bits per table cell), ours modelled -> D | ULPack published: MultiBERTs 0.7975 -> 0.7809 | 0.7920; Amber 0.4218 -> 0.4090 | 0.4167; BLOOM 90k->91k 0.3325 -> 0.3256 | 0.3294; 85k->90k 0.4198 -> 0.4096 | 0.4157; 80k->90k 0.4657 -> 0.4524 | 0.4605; 20k->30k 0.6558 -> 0.6044 | 0.6348; 10k->20k 0.6955 -> 0.6288 | 0.6682 (our measured today 0.6594). Below ULPack on all seven, by 0.4-3.9 points. Share of sign flips: 0.8% (1k spacing), 2-3% (5k-10k late), 15.6-20.4% (early 10k), 9.9% (MultiBERTs).
- PROTOTYPE (real bytes, laptop, compact, 1 thread, zig cc): real bf16 pair 42.25% -> 40.63% (estimate said 40.58%), encode 241 -> 286 MB/s, decode 396 -> 469; synthetic 32-bit pair 58.86 -> 57.47%, 462 -> 438 / 869 -> 967. Same bytes with 1 and 4 threads; damaged-input test 3000 trials: 0 silently wrong. Block mode number 5 in the prototype (main session says use 13). Tables: symbol list or bitmap + 11-bit frequencies.
- Flipped values are tiny magnitudes crossing zero: 89% of them below the 10% quantile of magnitudes; 23% of all values below that quantile flip.
- Server run 7 (45850108902): old vs prototype, x86 and ARM, clang, results\\f7_result-*.txt - the real sizes against ULPack and clean speeds. Read before quoting.
- Agreed with the main session: it integrates the diff after run 7; it will test the same idea for the fast planes mode separately. Not verified by me: worst-case block size vs fdl4_bound / S->tmp.
"""
if "Sign-flip symbol (variant D)" not in t:
    open(m, "a", encoding="utf-8", newline="\n").write("\n" + add.lstrip("\n"))
print("appended")
