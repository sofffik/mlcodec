m = "C:/Users/Sofi Budman/.claude/projects/C--Users-Sofi-Budman/memory/mlcodec-package-state.md"; t = open(m, encoding="utf-8").read()
add = """
## Sofi's CPU+GPU placement idea: first table from measured laptop constants (2026-11-26, `C:\\tmp\\ckpt-pub\\placement_table.py`)
- Her idea ("umnaya kombinaciya na codec mezhdu resursami GPU and CPU") = a planner that puts each part of the model in the cheapest tier that still delivers it in time. It is NOT the fused GPU kernel the fork built and found published; see [[sofi-idea-is-not-the-tested-variant]]. Prior-art search on HER formulation launched (helper), result pending at the time of this note.
- Constants (fork, RTX 4050 6 GB + i5-12450HX, toy bf16 models, warm GPU): upload 7-11 GB/s (derived, lower bound); GPU decode-then-use +11-12 ms per GB per pass; CPU decode + upload +200-360 ms per GB; plain pass 20-26 ms/GB at 1x512 tokens, 139-168 at 8x512. Cold GPU decodes at only 7-8 GB/s.
- Tiers per GB of bf16: A decoded on card (memory 1.00, +0); B compressed on card (0.68, +11.5 ms); D raw byte on card + coded exponent byte (0.18) uploaded each pass (0.50, +28-37 ms; NOT built, computed); C all compressed in RAM, uploaded compressed, decoded on card (0, +73-109 ms); P plain offload (0, +91-143 ms).
- Extra ms per GB per pass, ordinary offload / compress-on-card / smart mix, upload 7 GB/s: card holds 25% of the model 109 / 96 / 73; 40% 86 / 67 / 52; 50% 71 / 48 / 37; 60% 57 / 27 / 23; 68% and above: smart = compress-on-card (12 ms and less). At 11 GB/s: 69 / 62 / 51, 55 / 45 / 37, 45 / 34 / 28, 36 / 21 / 19.
- Reading: the gain exists when the card holds 25-60% of the model: 1.2-1.3x less added time than compress-on-card plus offload, 1.5-1.9x less than ordinary offload. Above 68% there is nothing to add. **CPU entropy decoding never enters the best mix on these constants** (2-5 GB/s against 50+ on the card): the CPU side's useful role is holding compressed data and streaming it, not decoding. Not covered: training state, many fine-tunes as deltas, cold GPU, other hardware, contention.
"""
if "Sofi's CPU+GPU placement idea: first table" not in t:
    open(m, "w", encoding="utf-8", newline="\n").write(t.rstrip("\n") + "\n" + add)
print("saved")
