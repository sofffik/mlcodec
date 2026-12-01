m = "C:/Users/Sofi Budman/.claude/projects/C--Users-Sofi-Budman/memory/mlcodec-package-state.md"; t = open(m, encoding="utf-8").read()
add = """
## Our codec on ULPack's Table 2 (fork run 2, 2026-11-26, results\\f2_result-*.txt; codec commit efbd7b9 = 0.2.11; Xeon 6975P-C and Neoverse-N2 runners, 1 thread, their protocol)
- All pairs restored bit for bit. Ratio = compressed / target payload, mean over pairs. Ours compact / ours fast / ULPack / FM-Delta / ZipNN (published):
  - BLOOM-176B shard 36, 10k spacing (8 pairs): 0.5800 / 0.5861 / 0.5705 / 0.6129 / 0.6197
  - BLOOM 5k spacing (8 pairs, ARM): 0.5368 / 0.5457 / 0.5267 / 0.5679 / 0.5880
  - BLOOM 1k spacing (3 pairs): 0.3287 / 0.3341 / 0.3255 / 0.3677 / 0.4483
  - Amber-7B shard 2, ckpt_100 -> 101: 0.4220 / 0.4351 / 0.4167 / 0.4660 / 0.5152
  - MultiBERTs 80k -> 100k (float32): 0.7978 / 0.8003 / 0.7920 / 0.8116 / 0.8099
- **Verdict: ULPack is smaller than us on every row, by 0.3-1.0 points (1.0-1.9% relative); we are smaller than FM-Delta and ZipNN on every row** (vs ZipNN -1.5% MultiBERTs ... -27% BLOOM 1k). One pair where we beat ULPack: BLOOM 10k -> 20k (0.6594 vs 0.6682). Worst pair: 20k -> 30k, +1.85 points.
- Same data confirmed: ZipNN re-run here on XOR residuals gives 0.8099 on MultiBERTs (published 0.8099), 0.4540 vs 0.4515 (BLOOM 90k -> 91k), 0.5223 vs 0.5152 (Amber), 0.5564 vs 0.5453 (BLOOM 80k -> 90k).
- Speed, one thread: ours compact 290-324 MB/s encode, 405-409 decode (ARM 234-243 / 316-330); ours fast 240-610 encode, 410-2400 decode - the fast figures are polluted downward because the files were memory-mapped and the fast profile ran first (disk reads inside the timing). ULPack published 43 / 39 MB/s (Xeon 8358), FM-Delta 46 / 50, ZipNN 432 / 877; ZipNN here 371-573 / 936-1044. So the compact profile is about 7x / 10x faster than ULPack at 1-2% larger files; NOT a same-machine comparison. My pre-stated "10-20x" was too high for encode.
- Pythia-70m row is NOT comparable in this run: the safetensors at step100000/101000 load as float32 (16-bit-valued), ours 0.3040 fast / 0.3015 compact of 32 bits = 60.8 / 60.3% of 16 bits, i.e. the earlier float16 result (ULPack 60.1%).
- Their remaining edge to study if size parity matters: two "refinement bits" coded with context (reference exponent, bit length) after the bit length; we code fewer bits with context.
"""
if "Our codec on ULPack's Table 2" not in t:
    open(m, "a", encoding="utf-8", newline="\n").write("\n" + add.lstrip("\n"))
print("appended")
