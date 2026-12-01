m = "C:/Users/Sofi Budman/.claude/projects/C--Users-Sofi-Budman/memory/mlcodec-package-state.md"; t = open(m, encoding="utf-8").read()
add = """
## Round 40 regression, maxbits rule, fork's f7, memory fix (2026-11-26, evening)
- **Round 40 (verification clean, 4 systems): whole-block mode 12 at up to 6 bits/value made the FAST profile 3-4 points BIGGER on four real fine-tunes** (20.2 -> 24.3%, 28.4 -> 31.9%). Cause: the byte code ignores the number's exponent; in real models the step count depends on the weight's size; the rule had been tuned on synthetic data where it does not. Fix (commit 0a9819f): `enc_small(..., maxbits)`: fast passes 2, compact passes 6 and keeps the smallest. LESSON: a rule tuned on synthetic data must be checked on the real fine-tunes BEFORE it is committed.
- **Fork's f7 (ULPack pairs, compact, 1 thread): mode 13 is smaller than ULPack on all 7 pairs** (Amber 0.4095 vs 0.4167; MultiBERTs 0.7819 vs 0.7920; BLOOM 90k->91k 0.3259 vs 0.3294; 85k->90k 0.4100 vs 0.4157; 80k->90k 0.4528 vs 0.4605; 20k->30k 0.6051 vs 0.6348; 10k->20k 0.6294 vs 0.6682), but **decode 10-19% slower than mode 0** on the runners (x86 320 -> 290 MB/s, ARM 320 -> 260). My round 43 is the cross-check of the sizes.
- Decoder changed to per-symbol tables (commit 5039cf1, same bytes); round 46 times 0a9819f against 5039cf1 in one job. Cause of the loss NOT confirmed until that result.
- **Memory (fork's memtest, now `benchmarks/checkpoint_memory.py`):** TorchCheckpointWriter and the Lightning callback held two copies of the checkpoint at the peak (2.09x), the callback two permanently (2.08x). Fixed by releasing the old reference before copying: peak 1.32x, held 1.09x. The callback keeps `last_prev` only with `restore=True`. STILL OPEN: 1.09x of the checkpoint held in RAM between saves (84 GB checkpoint -> 84 GB of host RAM); options not built: reference on local disk (memory-mapped), or read the previous file back (chains need keyframes).
- Sofi to the fork: "vazhny i razmer i skorost', podumaj o tom kto obuchaet, ego limity i chto emu nuzhno". Fork proposed an "auto" profile chosen by storage speed; no decision from her.
- One-off: a third save in the memory test took 29 s / 15 s once, 0.3 s in two reruns and in a profile; C: was 99% full (8.6 GB free) and the test suite had just run. Not reproduced, cause not measured.
"""
if "Round 40 regression, maxbits rule" not in t:
    open(m, "w", encoding="utf-8", newline="\n").write(t.rstrip("\n") + "\n" + add)
print("saved")
