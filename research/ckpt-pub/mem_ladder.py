import shutil
shutil.copy("C:/tmp/ckpt-pub/gpu_versions2.py", "C:/tmp/mlcodec-pkg/benchmarks/gpu_versions_ladder.py")
shutil.copy("C:/tmp/ckpt-pub/payload/ft_density.py", "C:/tmp/mlcodec-pkg/benchmarks/finetune_density.py")
m = "C:/Users/Sofi Budman/.claude/projects/C--Users-Sofi-Budman/memory/mlcodec-package-state.md"; t = open(m, encoding="utf-8").read()
add = """
## Versions on one card, LADDER form (2026-11-26, night) - Sofi was right that I had missed something
- I reported "about 1.75x more versions without a decoder, 4x needs a real decoder". Sofi: "ty chto-to propustil, dolzhno byt' v 4 raza men'she". She was right. What I had missed: (1) I stored a POSITION for every value that did not fit the short code (10 bytes each); positions are unnecessary, exceptions can be taken IN ORDER from the next stream (on the card: `masked_scatter_`, i.e. a running count); (2) I tried only two widths; a ladder 2 -> 4 -> 8 -> 16 bits fits each fine-tune.
- `benchmarks/gpu_versions_ladder.py`, RTX 4050, bit-exact both ways (version rebuilt, base restored): real SmolLM2-360M-Instruct 90.8% -> **58.2%** of a full copy (ladder 8-16; mlcodec compact in RAM 43.7%); Pythia pair 87.8 -> 57.6%; SYNTHETIC light fine-tune (20% of values moved 1-2 steps) 25% -> **13.5%** (ladder 2-4-8-16; RAM 6.7%). Versions beside the base on 6.4 GB: 7 full copies, 13 real-Instruct ladders, 58 light ladders. Switch 174-212 ms for 724 MB with plain torch ops (upload of a full copy from RAM: 110 ms) - no speed gain yet.
- Estimate for the 10 real fine-tunes from round 41 counts with the 4-8-16 ladder: 26, 28, 30, 30, 32, 37, 47, 58, 59, 75% (median ~34%); the 2-bit rung should lower the light ones further. Exact numbers = round 44.
- Not done / known under another name: per-block width selection (frame-of-reference bit packing, "PFOR" in databases) would close more of the gap to the entropy-coded size (median ~24%); a fused kernel for the switch.
- LESSON (again [[sofi-idea-is-not-the-tested-variant]] and [[post-mortem-every-failed-expectation]]): when my prototype falls short of her expected factor, look for waste in MY encoding (here: positions, two widths) before reporting a limit.
"""
if "Versions on one card, LADDER form" not in t:
    open(m, "w", encoding="utf-8", newline="\n").write(t.rstrip("\n") + "\n" + add)
print("saved")
