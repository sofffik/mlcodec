m = "C:/Users/Sofi Budman/.claude/projects/C--Users-Sofi-Budman/memory/mlcodec-package-state.md"; t = open(m, encoding="utf-8").read()
add = """
## ESTIMATE: two context-coded bits below the leading one, folded into the DELTA symbol (2026-11-26, fork run 3, results\\f3_result-ubuntu-latest.txt; script C:\\tmp\\ckpt-pub\\fork\\payload_rf\\refine_est.py)
- Sofi asked "can we add this?" after the ULPack-table result. NOT implemented; offline estimate only (ideal static-table entropy per 2^20 block + 12 bits per non-empty table cell).
- Idea: symbol = (L, q1, q2) instead of L (L = bit length of zigzag difference), same context (exponent class of ref), L-3 raw bits instead of L-1. ONE symbol per value as now, so the same number of coder steps; 16-bit needs exactly 64 symbols (= NSD today), 32-bit needs 128 (NSD must double). Needs a new block mode / format version.
- Model check: "ours as modelled" vs measured compact: 0.7975 / 0.7978 (MultiBERTs), 0.4218 / 0.4220 (Amber), 0.3325 / 0.3327 (BLOOM 90k->91k), 0.4657 / 0.4659 (80k->90k), local pair 0.4222 / 0.4225. So the model is within 0.03 points where the codec stays in DELTA.
- Estimate now -> with 2 bits | ULPack published: MultiBERTs 0.7975 -> 0.7897 | 0.7920; Amber 0.4218 -> 0.4147 | 0.4167; BLOOM 90k->91k 0.3325 -> 0.3273 | 0.3294; 80k->90k 0.4657 -> 0.4582 | 0.4605; 20k->30k 0.6558 -> 0.6325 | 0.6348 (measured today 0.6533: some blocks choose SINGLE). So ~0.2 points BELOW ULPack on all five; gain 0.5-0.8 points near, 2.3 points at 20k->30k. One bit alone gives about 60% of it. One table set per tensor (ULPack's choice) = per block, no difference.
- BLOOM 10k->20k: DELTA even with 2 bits (0.6659) stays above what the codec already gets by choosing SINGLE (0.6594; ULPack 0.6682): no change there.
- WRONG PREDICTION (mine): "will not fully catch up on 20k->30k". It catches up; the gain there is 3x larger than elsewhere. Cause being measured in fork run 5 (per-bit-length breakdown, why.py).
- Unknown: why the estimate lands below ULPack with what looks like their own trick; real speed after the change; 5k rows and the other 10k pairs not estimated. Do not claim "smaller than ULPack" until the real codec is run on their table.
"""
if "ESTIMATE: two context-coded bits" not in t:
    open(m, "a", encoding="utf-8", newline="\n").write("\n" + add.lstrip("\n"))
print("appended")
