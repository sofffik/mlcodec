m = "C:/Users/Sofi Budman/.claude/projects/C--Users-Sofi-Budman/memory/mlcodec-package-state.md"; t = open(m, encoding="utf-8").read()
add = """
## Round 29 (2026-11-26, EPYC 9V74 + Neoverse-N2; read by the fork session, codec source stays with the main session)
- Sanitizers clean on both, hashes identical on 4 systems and equal to rounds 27-28, 7 test files pass.
- **FAILED expectation:** the narrow-block fast path (e9c4841) did not restore 16-bit-valued float32 single encode: still x0.85-0.88 of 0.2.9 (fast), x0.93-0.94 (compact). Post-mortem: I assumed the three-counter pass was the cost without timing the phases; with the fix the new path has no more whole-block passes than 0.2.9, so the cost is elsewhere in the 32->16 narrowing path. Not profiled. Passed to the main session.
- **Share of optimizer state a step does not touch** (Sofi's point: such values need no unpack/repack, only value-at-last-change + step number). Pythia-70m fine-tune, v equal to exact mul32 replay: 39.9% of the whole state over 1 step, 37.3% over 10, 35.2% over 100. Input embedding (37% of parameters): 99.8 / 98.9 / 94.8%, of which 85% never touched at all. Other tensors: 5.3 / 1.9 / 0.8% (my "0%" guess was slightly off). CAVEAT to state every time: tiny fine-tune on one text with batch 128 tokens; a large LLM has ~1-3% of parameters in embeddings and a big batch touches most of the vocabulary each step, so this does not transfer; recommender-style models (huge sparse tables) are where it would.
- Two sessions were editing C:\\tmp\\mlcodec-pkg at once on 2026-11-26 (main session + its fork). Agreed split: main session owns fdl4 source, torch_ckpt.py, ckpt-pub\\payload, commits and bench rounds; a fork must not `git add -A` there. Check `list_sessions` for a running parent before editing shared folders.
"""
if "## Round 29 (2026-11-26" not in t:
    open(m, "a", encoding="utf-8", newline="\n").write("\n" + add.lstrip("\n"))
print("appended")
