m = "C:/Users/Sofi Budman/.claude/projects/C--Users-Sofi-Budman/memory/mlcodec-package-state.md"; t = open(m, encoding="utf-8").read()
add = """
## Optimizer prediction gives NOTHING on dense large-scale pretraining (fork 1, round f12, 2026-11-26)
- EleutherAI Deep Ignorance 6.9B, DeepSpeed bf16 ZeRO shards, gaps 1 / 9 / 1192 steps: prediction never chosen on any tensor; predicted = delta to the byte. 9 steps: whole shard alone 83.2%, delta 69.8% (fp32 master 53%, Adam v 73%, Adam m 83% = no gain over alone).
- My reading (not measured): in steady pretraining every value gets a gradient every step and v is near its stationary value E[g^2], so beta^K * v is FARTHER from the new v than v itself. Our Pythia-70m gain (35.17 -> 29.50%) came from values WITHOUT gradient (unused embedding rows, weights only shrunk by weight decay). So: claim the prediction for fine-tunes / sparse-gradient parameters, never for dense pretraining state. Untested idea: per-tensor affine a*v+b (a ~ 1).
- Pythia neox-ckpt-* optimizer files are ONE upload reused on every step branch (same sha256): never use them as an optimizer trajectory.
- DeepSpeed keeps `step` in param_groups (fixed in commit after c1ccf67). Loading those files needs deepspeed classes; fork's stub Unpickler: C:\\tmp\\ckpt-pub\\fork\\payload_py\\optim_real.py.
"""
if "Optimizer prediction gives NOTHING on dense" not in t:
    open(m, "w", encoding="utf-8", newline="\n").write(t.rstrip("\n") + "\n" + add)
print("saved")
