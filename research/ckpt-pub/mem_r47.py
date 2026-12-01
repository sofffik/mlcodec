m = "C:/Users/Sofi Budman/.claude/projects/C--Users-Sofi-Budman/memory/mlcodec-package-state.md"; t = open(m, encoding="utf-8").read()
add = """
## Memory for whoever trains; slow saves on the laptop; rounds 44 and 47 (2026-11-26, night)
- Sofi: "ok" to the fork's "auto" profile (my reading: build it), and for the three open items "izuchi pochemu i najdi reshenie".
- **Reference on disk (commit 6e28def):** `TorchCheckpointWriter(ref_dir=)`, `LightningMLCodecCallback(ref_dir=)`: reference = raw scratch file, memory-mapped, rewritten in place (`torch_ckpt._DiskRef`); with restore=True two files alternate. Files byte-identical to the in-memory reference. Own memory (Windows private bytes) held between saves 1.18x -> 0.02x of the checkpoint; cost = one raw checkpoint of local disk. Working set still shows ~1x (mapped pages, reclaimable). NOT measured: under a hard memory limit on Linux; with tensors on a GPU.
- Found while measuring, both fixed: (1) `trim()` left the calling thread's output buffer (as large as the largest tensor) allocated after every save; (2) `torch_save` converted EVERY tensor before coding the first (`plan = [...]`), i.e. a full host copy of a GPU state; now one tensor at a time, same bytes.
- Remaining transient in a save: ~27 MB of codec scratch per thread (fixed) + 1.13x the largest tensor + one predicted reference.
- **The 29 s save was the laptop, not the package:** in a profile 93-98% of a slow save is inside `file.write`; plain writes of the same bytes with no mlcodec stall too (4-10 s, 3 of 42; saves 3 of 42); slow periods come in bursts; disk had 25 GB free and was idle meanwhile; SentinelAgent.exe used 0.7-1.8 cpu-s during slow writes against 0-0.5 otherwise. Mechanism inside Windows not identified. My first guess (disk 99% full) was wrong. Never report save/load times from the laptop when a file write is inside the timed region.
- **Round 44 (ladder on a card, 10 real fine-tunes, % of a full copy):** 15.6, 21.7, 23.1, 25.7, 27.4, 37.3, 47.0, 58.2, 58.7, 78.6; median 32%. Sofi's "4x smaller" holds for the five light ones (3.6-6.4x), not for Instruct-type (1.7x). **Round 47 (first width per block of 4096):** no gain from per-block choice (blocks of one model all pick the same width); the gain is a 1-bit rung (lr1e-5 15.6 -> 12.5, NuExtract 23.1 -> 19.2) and identical tensors (12.5 -> 0.2). My prediction for NuExtract (unchanged values clustered) was wrong: 99.9% of its blocks pick 1 bit, so the 83% unchanged values are spread evenly.
- Fork 1 (local_3e2db569) stopped: monthly Fable spend limit, resets Dec 2. This session may hit the same limit.
"""
if "Memory for whoever trains; slow saves" not in t:
    open(m, "w", encoding="utf-8", newline="\n").write(t.rstrip("\n") + "\n" + add)
print("saved")
