m = "C:/Users/Sofi Budman/.claude/projects/C--Users-Sofi-Budman/memory/mlcodec-package-state.md"; t = open(m, encoding="utf-8").read()
add = """
## Profile auto, T4 card run, Colab capacity (2026-11-26, late night)
- **Profile auto (commit c1ccf67):** `level="auto:<storage MB/s>[:<threads>]"`; C `fdl4_encode3(..., double kb)`, kb = threads*1e9/storage B/s; each block coded by both profiles, kept by smaller bytes*kb + dec_ns(form) (fixed per-form ns/value constants: stored 0.15, planes 0.8, prefix 2.0/1.2, mode 12 1.4, mode 13 5.0, rANS 6.0, mode 11 0.3+4*changed share, wrappers 3.0). Format/decoder unchanged; encode ~2x. Local test passes (tests/test_auto_profile.py). Round 48 (run 45869466427) measures whether it picks right at 25/100/400/1600 MB/s. Prediction: auto <= 1.02x best of two everywhere.
- **T4 (Colab, 15.6 GB) versions on a card, 12 real fine-tunes, all bit-exact both ways:** sizes equal the server estimate (SmolLM2: 12.3-59.0%; Qwen-0.5B: Instruct 58.7, NuExtract 17.2 (1-bit rung), Coder 100; Qwen-1.5B-Instruct 37.3). Versions beside the base: SmolLM2 19 full copies vs 33-158 versions; Qwen-1.5B 3 vs 10. Switch on the card 150-250 ms (0.7 GB), 718 ms (3.1 GB) vs upload of a full copy from pinned RAM 59 / 250 ms (~12 GB/s): the card form is 2.5-4x SLOWER to switch than uploading; its gain is density only. CPU decode + upload of mlcodec: 330-780 ms (0.7 GB), 2.5 s (3.1 GB).
- Colab account takes 2 machines at once; A100/L4 "Service Unavailable" (capacity) on 2026-11-26 evening, H100 not entitled. Launcher C:\tmp\ckpt-pub\colab\launch_big.sh retries and starts gpu_card2.py (Qwen2.5-7B + 4 fine-tunes; base part that fits on the card).
- Fork 2 (lossy) suggests an integer-delta block mode (stored integers + one float step q per tensor) for its closed-loop rounded checkpoints (~1.4 bits/weight/change at q=1e-4, no damage); a codec/format decision for Sofi, not built.
"""
if "Profile auto, T4 card run" not in t:
    open(m, "w", encoding="utf-8", newline="\n").write(t.rstrip("\n") + "\n" + add)
print("saved")
