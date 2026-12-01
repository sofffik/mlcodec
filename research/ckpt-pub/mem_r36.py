import shutil, os
R = "C:/tmp/mlcodec-pkg/"
os.makedirs(R + "benchmarks/results/analysis-2026-11-26", exist_ok=True)
shutil.copy("C:/tmp/ckpt-pub/results/r36_result-ubuntu-latest.txt", R + "benchmarks/results/analysis-2026-11-26/")
shutil.copy("C:/tmp/ckpt-pub/payload/ft_density.py", R + "benchmarks/finetune_density.py")
m = "C:/Users/Sofi Budman/.claude/projects/C--Users-Sofi-Budman/memory/mlcodec-package-state.md"; t = open(m, encoding="utf-8").read()
add = """
## Round 36 (2026-11-26): what one more fine-tuned version costs next to its base (`benchmarks/finetune_density.py`, models downloaded ON THE SERVER - Sofi: "skachaj na server", nothing to the laptop)
- Bases Qwen2.5-0.5B, SmolLM2-360M, Qwen2.5-1.5B; top "base_model:finetune" listings by downloads, 20 processed, all round trips exact. The script's headline "median 39.4% of 20" is NOT usable: the listing mixes three things.
- **True fine-tunes (10 distinct), cast to the base's bfloat16 as a server would hold them, delta vs base, % of 16-bit size:** 6.7, 8.2, 16.0, 19.3, 20.2, 28.4 (Qwen-1.5B-Instruct), 35.1, 43.8, 46.1 (SmolLM2-Instruct), 47.1 (Qwen-0.5B-Instruct). Median ~24%. Alone every model is 66.5%. So ~2.7x more versions per GB than a per-model GPU decompressor (65-70%).
- **Listed as fine-tunes but independent weights (Qwen Coder x2, Math, VibeVoice, Sailor2): 66.5%, zero gain** (our coder falls back to alone, no loss; ZipNN delta gets WORSE, 68.6-69.5%).
- Copies / re-uploads (5): 0-9% or identical to the official Instruct; not counted.
- Against ZipNN delta where run: 47.1 vs 54.9, 46.1 vs 54.4, 28.4 vs 40.6, 43.8 vs 48.8, 19.3 vs 31.6.
- My prediction (community median ~42%) was too pessimistic: I extrapolated from two official Instruct models (long instruction tuning) to community fine-tunes, which are short and move the weights far less.
- Published in float32 over a bf16 base (4 models): as stored 52-67% of the float32 file (756-976 MB) while the bf16-served form costs 48-254 MB: the low 16 bits of a float32 fine-tune are noise that serving throws away.
- **Gaps found:** (1) a tensor IDENTICAL to its reference decodes at only 0.7 GB/s (4 threads) against 1.5-1.7 GB/s for ordinary deltas and 6-8 GB/s alone: no "same as reference" block mode. (2) a float16 fine-tune of a bfloat16 base cannot be delta-coded as stored (16-bit types differ; 84.85% alone, 19.3% once cast).
- CPU decode of a delta: 0.45-1.8 s per model (630-1740 MB/s, 4 threads). GPU side not measured (no GPU on the runners).
"""
if "Round 36 (2026-11-26): what one more fine-tuned version costs" not in t:
    open(m, "w", encoding="utf-8", newline="\n").write(t.rstrip("\n") + "\n" + add)
print("saved")
