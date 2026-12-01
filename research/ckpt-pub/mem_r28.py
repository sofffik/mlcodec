m = "C:/Users/Sofi Budman/.claude/projects/C--Users-Sofi-Budman/memory/mlcodec-package-state.md"; t = open(m, encoding="utf-8").read()
add = """
## 0.2.10 released locally (2026-11-26, round 28 verified; commit e9c4841 on `private/mlcodec`, wheel in dist/)
- Round 28 (Xeon 6975P-C + Neoverse-N2): sanitizers clean again, bytes identical on 4 systems and identical to round 27, 7 test files pass. Sample-before-count fix worked: plain float32 single encode x1.07-1.12 of 0.2.9 (was x0.90-0.94). Wrapped blocks, 1 thread fast: decode x0.80-0.99 of 0.2.9, x1.5-3.1 of ZipNN.
- 16-bit-valued float32 single encode was still x0.84-0.87 of 0.2.9; fix (cheap whole-block check first) is in 0.2.10, same bytes, server timing = round 29 (not yet read).
- **Checkpoint with exact replay, real Pythia-70m AdamW**: whole checkpoint vs earlier one, fast: 1 step 35.17 -> 30.63%, 10 steps 42.70 -> 37.86%, 100 steps 48.73 -> 44.72%. v at 10 steps 40.6 -> 29.7%, m 54.3 -> 50.7%. Save 0.85 s -> 1.05-1.24 s, load 0.57 -> 0.69-0.87 s (NumPy, one thread: threading it is the obvious next speed-up). Exact replay added only ~1 point over the one-multiplication prediction on this model (toy model had shown far more).
- **Weights-alone gap explained (measured):** the 31% of weights never touched by training (unused embedding rows) have middle byte 3.98 bits, low byte 0.99 bits; touched weights 8.00 / 8.00. They are fp16 originals that only went through weight decay (factor float32(1-1e-7) = 1-2^-23, so the mantissa drops ~1-2 ulp per step). Estimate if the two groups are coded apart: ~71% vs ZipNN 72.84%; a plain byte-plane mode without the split: ~76%. NOT built. Decision pending with Sofi (complexity vs a narrow case).
- Sofi's idea 2026-11-26 (in conversation): optimizer state in training memory need not be unpacked/repacked - untouched values are a known function of (value at last change, steps since). Round 29 part D measures the untouched share per 1/10/100 steps by tensor group. My stated caveat: dense layers get a non-zero gradient everywhere, so the exact saving is the input-embedding share (large in recommender models and small LMs, ~3% in a 7B LLM) - check against the measurement before repeating it.
- agent-memory plugin PostToolUse hook fails on every tool call (unquoted path with the space in "Sofi Budman"); harmless noise, plugin config needs quoting.
"""
if "0.2.10 released locally" not in t:
    open(m, "w", encoding="utf-8", newline="\n").write(t.rstrip("\n") + "\n" + add)
print("saved")
