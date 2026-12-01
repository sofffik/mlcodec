import shutil, os
m = "C:/Users/Sofi Budman/.claude/projects/C--Users-Sofi-Budman/memory/mlcodec-package-state.md"; t = open(m, encoding="utf-8").read()
add = """
## Size checks, round 26 (2026-11-25, Xeon 6975P-C, analysis only; report `C:\\tmp\\ckpt-pub\\results\\r26_result-ubuntu-latest.txt`)
- **Low-rank prediction of fine-tune deltas: NO on real pairs.** SmolLM2-360M->Instruct: top 4/16/64 singular directions hold 9/21/45% of the difference's energy (median); Qwen2.5-0.5B->Instruct 2/5/16%. Size plain delta 44.00% -> rank-4 44.77%, rank-16 48.44% (worse). Mechanism works on a made-up rank-16 update (40.6% -> 9.35%); a real LoRA-merged model was not tested.
- **Exponent given neighbours: not worth it.** Left / above: 0.02 points. Row+column scale class: 66.25 -> 66.05% (SmolLM2), 66.35 -> 66.09% (Qwen), fp32 OLMo 83.00 -> 82.98%.
- **Real Adam state (Pythia-70m fine-tuned 1100 steps, lr 1e-5, AdamW 0.9/0.999):** delta vs 1/10/100 steps earlier: weights 23.0/33.0/42.2%, m 50.2/54.3/56.2%, v 32.0/40.1/47.2%. Predicting v as beta2^K * v_prev: 22.0/30.7/38.9% (helps even at 100 steps). Momentum prediction of weights: 16.4/29.1/40.7% (little at 100). Whole checkpoint 35.1/42.5/48.5% plain.
- **HOLE FOUND:** each array ALONE: mlcodec 82.1 / 83.8 / 84.5% (w / m / v) vs ZipNN 72.8 / 64.1 / 62.6%. Cause (inferred, not yet verified by a fix): 31% of v and m are exact zeros (embedding rows never touched) and ~37% of weights are still fp16-valued; the fp32 single mode pays 24 raw bits for every such value because narrowing is all-or-nothing per block. Fix candidates: zero mask per block, split of 16-bit-valued values inside a 32-bit block. This run is a small fine-tune, not large-scale pretraining.
"""
if "Size checks, round 26" not in t:
    open(m, "w", encoding="utf-8", newline="\n").write(t.rstrip("\n") + "\n" + add)
os.makedirs("C:/tmp/mlcodec-pkg/benchmarks/results/analysis-2026-11-25", exist_ok=True)
for f in ("r20_result-ubuntu-latest.txt", "r26_result-ubuntu-latest.txt"):
    shutil.copy("C:/tmp/ckpt-pub/results/" + f, "C:/tmp/mlcodec-pkg/benchmarks/results/analysis-2026-11-25/")
print("saved")
