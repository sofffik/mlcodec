m = "C:/Users/Sofi Budman/.claude/projects/C--Users-Sofi-Budman/memory/mlcodec-package-state.md"; t = open(m, encoding="utf-8").read()
add = """
## DFloat11 vs our GPU prototype, SAME card and weights (2026-11-26, laptop RTX 4050; `C:\\tmp\\ckpt-pub\\fork\\gpu_vs_df11.py`, gpu_vs_df11_result.txt)
- Method: DFloat11 0.5.0's own encoder (`dfloat11_utils.encode_weights`) and kernel (`decode.ptx` via cupy, preallocated output) called directly on the same 24 real-bfloat16 matrices (width 2048 x 6 blocks, 0.60 GB) as ours; one token = every matrix once as matrix x vector (cache-free). Both restore weights bit for bit.
- **Their decoder beats ours:** decode only 70.7 GB/s vs ours 55 (S=256) / 64 (S=64). Stored size 66.9% vs ours 67.7% / 69.5%. Decode-then-multiply: DFloat11 10.9-11.0 ms, ours 12.2-14.4 ms (plain 3.7-4.3 ms).
- **Our fused multiply beats their decode-then-multiply:** 6.8 ms at S=64 (size 69.5%) or 8.3 ms at S=256 (size 67.7%) vs their 10.9-11.0 ms. Extra time per GB of weights per token: DFloat11 11-12 ms, ours fused 4.2-7.6 ms.
- Their Python encoder is ~5x slower than our numpy one (139 s vs 27 s for 0.6 GB); both are prototypes in that respect.
- Caveats: plain timing moved 3.7 -> 4.3 ms between two runs, so ratios are +-15%, compare milliseconds; one card; a token here is matrix-vector products only (no attention/normalisation), which flatters every compressed variant equally; chained results of fused vs plain differ (7.7e-2) only because plain rounds every layer output to bfloat16 and fused keeps float32 - a single multiply matches the exact product to 1e-7.
- **INCIDENT:** `pip install "dfloat11[cuda12]" transformers` (suggested by me, run by Sofi) replaced torch 2.5.1+cu121 with torch 2.15.0+cpu. Restored with `pip install "torch==2.5.1+cu121" --index-url https://download.pytorch.org/whl/cu121 --no-deps` (25 min, 2.4 GB). LESSON: before suggesting a pip install on this machine, run `pip install --dry-run` (or use `--no-deps` / a venv) and read what it would replace; torch is pulled by accelerate/transformers.
"""
if "DFloat11 vs our GPU prototype, SAME card" not in t:
    open(m, "a", encoding="utf-8", newline="\n").write("\n" + add.lstrip("\n"))
print("appended")
