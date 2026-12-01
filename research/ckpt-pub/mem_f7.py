m = "C:/Users/Sofi Budman/.claude/projects/C--Users-Sofi-Budman/memory/mlcodec-package-state.md"; t = open(m, encoding="utf-8").read()
add = """
## Wider DELTA symbol, REAL bytes on ULPack rows + clean speed (fork run 7, 2026-11-26, results\\f7_result-*.txt; integrated by the main session as block mode 13, commit e4a98e4)
- Compact, 1 thread, old (be94bd3) vs prototype, both built with clang on the runner; all chunks bit-exact. old -> new | ULPack: Amber 0.4220 -> 0.4095 | 0.4167; MultiBERTs 0.7978 -> 0.7819 | 0.7920; BLOOM 90k->91k 0.3327 -> 0.3259 | 0.3294; 85k->90k 0.4200 -> 0.4100 | 0.4157; 80k->90k 0.4659 -> 0.4528 | 0.4605; 20k->30k 0.6533 -> 0.6051 | 0.6348; 10k->20k 0.6594 -> 0.6294 | 0.6682. **Smaller than ULPack on all 7 pairs, by 0.35-3.9 points** (7 of their 21 pairs; means of their rows not yet computed - main session's round 43 does that).
- SPEED COST (my "should not cost speed" and the laptop reading were WRONG): x86 EPYC 7763: encode x0.98, decode x0.90-0.91 on bf16 (320 -> 289 MB/s), x0.81 on float32 MultiBERTs (642 -> 522); ARM Neoverse-N2: encode x0.98, decode x0.81-0.83 (320-326 -> 260-269). Far pairs decode much slower (x0.60 at 20k->30k, x0.29 at 10k->20k) because the old codec coded many of those blocks without the reference (fast path) and the new one uses the reference. Cause of the 10-19% not measured; first suspect is the per-value arithmetic rebuilding z from the symbol (a 256-entry table of (length, top bits) would replace it). Laptop (zig) showed the opposite sign: do not trust laptop timings for this.
- vs ULPack's published 43 / 39 MB/s (other machine): 193 / 290 here = about 4.5x / 7.4x.

## MEMORY at save time (measured 2026-11-26, laptop, CPU tensors, 0.24-0.48 GB checkpoint = weights + 2 Adam moments; C:\\tmp\\ckpt-pub\\fork\\memtest.py)
- Extra memory beyond the live training state, in units of checkpoint size (peak during save / held between saves): torch.save 0.00 / 0.00; mlcodec without a reference 0.29 / 0.08; TorchCheckpointWriter 2.09 / 1.09; LightningMLCodecCallback 2.09 / 2.08; previous file read back as reference 1.30 / 0.08.
- Why: the reference is a full in-memory clone of the previous checkpoint (`_clone`), and the new clone is made while the old one is still alive. The Lightning callback also keeps `self.last_prev`, so it holds TWO clones all the time (looks unintended).
- Consequence: 7B parameters with Adam in float32 = 84 GB checkpoint -> about +90 GB held and +175 GB at peak. A blocker on single-GPU cloud machines. Not measured: GPU tensors (adds the CPU copy), large sizes, hooks other than Lightning.
- Fix direction (not built): take the reference tensor by tensor from the previous FILE (peak = a few largest tensors), which puts DECODE speed into every save - so decode speed matters to trainers too, not only to servers.
- INCIDENT: the first run of this test filled C: (pagefile growth with 2.9 GB RAM free); two cases failed with "No space left", rerun at half size; leftovers deleted. Check free RAM, not only free disk, before memory tests on this laptop ([[laptop-pagefile-eats-c-drive]]).
"""
if "REAL bytes on ULPack rows" not in t:
    open(m, "a", encoding="utf-8", newline="\n").write("\n" + add.lstrip("\n"))
print("appended")
